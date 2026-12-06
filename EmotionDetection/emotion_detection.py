"""Emotion detection module using the Watson NLP EmotionPredict service."""

import json
import requests

WATSON_EMOTION_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
WATSON_HEADERS = {
    "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
}


def _empty_emotion_response():
    """Return an emotion dictionary with None values for invalid input."""
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }


def emotion_detector(text_to_analyze):
    """Analyze the given text and return emotion scores and the dominant emotion."""
    if not text_to_analyze or not str(text_to_analyze).strip():
        return _empty_emotion_response()

    payload = {"raw_document": {"text": text_to_analyze}}
    response = requests.post(
        WATSON_EMOTION_URL,
        json=payload,
        headers=WATSON_HEADERS,
        timeout=10,
    )

    if response.status_code == 400:
        return _empty_emotion_response()

    formatted_response = json.loads(response.text)
    emotions = formatted_response["emotionPredictions"][0]["emotion"]

    emotion_scores = {
        "anger": emotions["anger"],
        "disgust": emotions["disgust"],
        "fear": emotions["fear"],
        "joy": emotions["joy"],
        "sadness": emotions["sadness"],
    }
    emotion_scores["dominant_emotion"] = max(
        emotion_scores, key=emotion_scores.get
    )
    return emotion_scores
