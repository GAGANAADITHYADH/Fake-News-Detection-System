"""
AI Fake News Detector - Core Detection Engine
Supports: English, Sinhala, Tamil (multilingual)
"""

import re
import random
from langdetect import detect, DetectorFactory
import logging

# Try to import transformers, but make it optional
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers not available, using rule-based detection only")

DetectorFactory.seed = 42
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Sinhala fake news keywords (transliterated)
SINHALA_FAKE_KEYWORDS = [
    "බොරු", "මිථ්‍යා", "ව්‍යාජ", "අසත්‍ය", "විකෘති",
    "breaking", "shocking", "exposed", "secret revealed"
]

# Tamil fake news keywords
TAMIL_FAKE_KEYWORDS = [
    "பொய்யான", "தவறான", "போலி", "கட்டுக்கதை",
    "viral", "shocking", "must share", "forward this"
]

# Universal red flag patterns
RED_FLAG_PATTERNS = {
    "CLICKBAIT_CAPS": r'\b[A-Z]{5,}\b',
    "EXCESSIVE_EXCLAMATION": r'!{2,}',
    "URGENT_SHARE": r'(share|forward|viral|breaking|urgent|must read)',
    "UNVERIFIED_CLAIM": r'(scientists say|doctors hate|one weird trick|you won\'t believe)',
    "ANONYMOUS_SOURCE": r'(sources say|reportedly|unnamed official|anonymous)',
    "CONSPIRACY_LANGUAGE": r'(they don\'t want you to know|hidden truth|cover.?up|deep state)',
    "EMOTIONAL_MANIPULATION": r'(shocking|outrage|unbelievable|disgusting|horrifying)',
    "FINANCIAL_SCAM": r'(earn \$|make money|get rich|investment opportunity)',
    "HEALTH_MISINFORMATION": r'(cure|miracle|doctors hate|100% effective|no side effects)',
    "POLITICAL_FEAR": r'(government hiding|protest now|revolution|they\'re coming)',
}

# Sri Lanka specific fake news patterns
SL_SPECIFIC_PATTERNS = {
    "ETHNIC_TENSION": r'(sinhala|tamil|muslim|buddhist|christian).{0,30}(attack|kill|destroy|hate)',
    "POLITICAL_HOAX": r'(president|minister|parliament).{0,20}(secretly|hidden|exposed|truth)',
    "COVID_MISINFO": r'(covid|vaccine|virus).{0,30}(hoax|fake|conspiracy|microchip)',
    "ECONOMIC_FEAR": r'(dollar|rupee|economy).{0,20}(collapse|crash|bankrupt|worthless)',
}


class FakeNewsDetector:
    def __init__(self):
        self.total_analyzed = 0
        self.fake_detected = 0
        self.real_detected = 0
        self._model = None
        logger.info("FakeNewsDetector initialized")

    def _load_model(self):
        """Lazy load the transformer model"""
        if not TRANSFORMERS_AVAILABLE:
            return None
        if self._model is None:
            try:
                self._model = pipeline(
                    "text-classification",
                    model="hamzab/roberta-fake-news-classification",
                    truncation=True,
                    max_length=512
                )
                logger.info("Transformer model loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load transformer model: {e}. Using rule-based detection.")
                self._model = None
        return self._model

    def detect_language(self, text: str) -> str:
        """Detect language of the input text"""
        try:
            # Check for Sinhala Unicode characters
            sinhala_chars = re.findall(r'[\u0D80-\u0DFF]', text)
            if len(sinhala_chars) > 3:
                return "sinhala"
            
            # Check for Tamil Unicode characters
            tamil_chars = re.findall(r'[\u0B80-\u0BFF]', text)
            if len(tamil_chars) > 3:
                return "tamil"
            
            # Use langdetect for other languages
            lang = detect(text)
            lang_map = {
                "en": "english",
                "si": "sinhala",
                "ta": "tamil",
                "zh-cn": "chinese",
                "ar": "arabic",
                "fr": "french",
                "de": "german",
                "es": "spanish",
            }
            return lang_map.get(lang, lang)
        except Exception:
            return "english"

    def extract_red_flags(self, text: str, language: str) -> list:
        """Extract red flags from the text"""
        flags = []
        text_lower = text.lower()
        
        for flag_name, pattern in RED_FLAG_PATTERNS.items():
            if re.search(pattern, text_lower, re.IGNORECASE):
                flags.append(flag_name.replace("_", " ").title())
        
        for flag_name, pattern in SL_SPECIFIC_PATTERNS.items():
            if re.search(pattern, text_lower, re.IGNORECASE):
                flags.append(f"[SL] {flag_name.replace('_', ' ').title()}")
        
        if language == "sinhala":
            for kw in SINHALA_FAKE_KEYWORDS:
                if kw in text:
                    flags.append(f"Sinhala Fake Keyword: {kw}")
        
        elif language == "tamil":
            for kw in TAMIL_FAKE_KEYWORDS:
                if kw in text_lower:
                    flags.append(f"Tamil Fake Keyword: {kw}")
        
        # Check text length and quality
        if len(text.split()) < 10:
            flags.append("Very Short Text (Low Context)")
        
        if text.count('!') > 3:
            flags.append("Excessive Exclamation Marks")
        
        caps_words = re.findall(r'\b[A-Z]{4,}\b', text)
        if len(caps_words) > 2:
            flags.append(f"Excessive Capitalization ({len(caps_words)} words)")
        
        return list(set(flags))

    def rule_based_score(self, text: str, red_flags: list) -> float:
        """Calculate fake news probability using rules"""
        score = 0.0
        
        # Base score from red flags
        score += min(len(red_flags) * 0.12, 0.6)
        
        # Text analysis
        text_lower = text.lower()
        
        # Positive signals (credible)
        credible_signals = [
            r'according to',
            r'study (shows|finds|reveals)',
            r'researchers (at|from)',
            r'published in',
            r'official (statement|report)',
            r'data (shows|suggests)',
        ]
        credible_count = sum(1 for p in credible_signals if re.search(p, text_lower))
        score -= credible_count * 0.08
        
        # Negative signals (fake)
        fake_signals = [
            r'share before (they|it)',
            r'they don\'t want',
            r'wake up (people|sheeple)',
            r'do your own research',
            r'mainstream media won\'t',
            r'the truth (about|they)',
        ]
        fake_count = sum(1 for p in fake_signals if re.search(p, text_lower))
        score += fake_count * 0.15
        
        return max(0.0, min(1.0, score))

    def generate_explanation(self, verdict: str, red_flags: list, score: float, language: str) -> str:
        """Generate human-readable explanation"""
        if verdict == "FAKE":
            if len(red_flags) == 0:
                return f"The AI model flagged this content as potentially misleading based on linguistic patterns, even without obvious red flags. Confidence: {score:.0%}."
            top_flags = ", ".join(red_flags[:3])
            return (
                f"This content shows {len(red_flags)} red flag(s) of fake news. "
                f"Main concerns: {top_flags}. "
                f"Language detected: {language.title()}. "
                f"Please verify through official sources before sharing."
            )
        elif verdict == "LIKELY FAKE":
            return (
                f"This content has {len(red_flags)} suspicious pattern(s) suggesting possible misinformation. "
                f"Exercise caution and cross-check with trusted news sources."
            )
        elif verdict == "UNCERTAIN":
            return (
                "This content has mixed signals. Some elements suggest credibility while others raise concerns. "
                "We recommend verifying key claims through multiple sources."
            )
        elif verdict == "LIKELY REAL":
            return (
                "This content appears credible with few suspicious patterns detected. "
                "However, always verify important information through trusted sources."
            )
        else:  # REAL
            return (
                "This content shows strong indicators of credibility with no significant red flags detected. "
                "Language and structure suggest factual reporting."
            )

    def analyze(self, text: str, language: str = "auto") -> dict:
        """Main analysis function"""
        # Detect language
        detected_lang = self.detect_language(text) if language == "auto" else language
        
        # Extract red flags
        red_flags = self.extract_red_flags(text, detected_lang)
        
        # Rule-based score
        rule_score = self.rule_based_score(text, red_flags)
        
        # Try transformer model
        model_score = None
        try:
            model = self._load_model()
            if model:
                result = model(text[:512])
                if result and len(result) > 0:
                    label = result[0]['label'].upper()
                    model_conf = result[0]['score']
                    model_score = model_conf if 'FAKE' in label else (1 - model_conf)
        except Exception as e:
            logger.warning(f"Model inference failed: {e}")
        
        # Combine scores
        if model_score is not None:
            final_score = 0.6 * model_score + 0.4 * rule_score
        else:
            final_score = rule_score
        
        # Determine verdict
        if final_score >= 0.75:
            verdict = "FAKE"
            label = "🚨 FAKE NEWS"
            credibility_score = int((1 - final_score) * 100)
        elif final_score >= 0.55:
            verdict = "LIKELY FAKE"
            label = "⚠️ LIKELY FAKE"
            credibility_score = int((1 - final_score) * 100)
        elif final_score >= 0.40:
            verdict = "UNCERTAIN"
            label = "🤔 UNCERTAIN"
            credibility_score = int((1 - final_score) * 100)
        elif final_score >= 0.20:
            verdict = "LIKELY REAL"
            label = "✅ LIKELY REAL"
            credibility_score = int((1 - final_score) * 100)
        else:
            verdict = "REAL"
            label = "✅ CREDIBLE"
            credibility_score = int((1 - final_score) * 100)
        
        explanation = self.generate_explanation(verdict, red_flags, final_score, detected_lang)
        
        # Update stats
        self.total_analyzed += 1
        if "FAKE" in verdict:
            self.fake_detected += 1
        elif verdict in ["REAL", "LIKELY REAL"]:
            self.real_detected += 1
        
        return {
            "verdict": verdict,
            "confidence": round(final_score, 3),
            "label": label,
            "language_detected": detected_lang,
            "explanation": explanation,
            "red_flags": red_flags,
            "credibility_score": max(0, min(100, credibility_score)),
            "processing_time": 0.0
        }
