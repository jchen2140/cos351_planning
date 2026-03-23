"""
COS351 Scam Ad Analysis Project - Approach Document and Implementation Framework
Focus: Meta Ad Library & Google Ad Library scraping + ML-based scam detection
"""

# ============================================================================
# PART 1: DATA COLLECTION & SCRAPING STRATEGY
# ============================================================================

"""
SCRAPING APPROACH:

1. META AD LIBRARY (preferred - more accessible)
   - Use: Meta Ad Library API (requires Business Account)
   - Endpoint: https://www.facebook.com/ads/library
   - Fields to extract:
     * Ad copy (text)
     * Images/video URLs
     * Publisher info
     * Creation/updated dates
     * Impressions, spend (if available)
     * Demographics
     * Landing page URLs
   - Rate limits: Respect API quotas
   
2. GOOGLE AD LIBRARY (more restrictive)
   - Limited API access (mostly web scraping)
   - Can access archived search ads via:
     * Google Ads Archive (limited, US political ads)
     * Gmail ads interface (terms of service restrictions)
   - Alternative: Web scraping Google Search Ad Library snapshot data
   
3. FALLBACK / SUPPLEMENTARY DATA SOURCES
   - Public scam databases (IC3, AARP fraud reports)
   - Twitter/Reddit scam posts
   - Email phishing databases
   - Manually curated datasets from security researchers
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import re
import json
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

try:
    from transformers import pipeline as hf_pipeline
    from sentence_transformers import SentenceTransformer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Transformers not installed - install with: pip install transformers sentence-transformers")

import warnings
warnings.filterwarnings('ignore')

SCAM_INDICATORS = {
    # E-Commerce Scam Indicators
    "ecommerce": {
        "keywords": [
            "liquidation sale", "clearance", "bogo", "mystery box",
            "first [0-9]+ customers", "zelle only", "venmo only",
            "cash app giveaway", "verified buyer", "top rated 2026",
            "best-seller", "highly recommended", "50% off", "90% off",
            "exclusive", "limited time"
        ],
        "hashtags": [
            "#GucciOutlet", "#RolexGiveaway", "#DiorSale", "#PerfectVersion",
            "#Replica", "#MysteryBox", "#AmazonSale", "#Liquidation",
            "#BlackFriday", "#CyberMonday", "#ClearanceSale", "#ExclusiveSale"
        ],
        "suspicious_domains": [".xyz", ".net", ".biz", ".site"],
        "suspicious_shorteners": ["bit.ly", "tinyurl"],
        "suspicious_emails": [
            "support@gmail.com", "support@hotmail.com", "support@outlook.com"
        ]
    },
    
    # Finance/Crypto Scam Indicators
    "finance_crypto": {
        "keywords": [
            "guaranteed returns", "no-risk crypto", "wallet verification",
            "smart contract audit", "quant trading", "proprietary trading",
            "passive income", "insider access", "bitcoin", "account suspended",
            "IRS notice", "Social Security", "1099-K", "1040", "W-2",
            "exclusive group", "WhatsApp group", "join our telegram"
        ],
        "hashtags": [
            "#FinancialFreedom", "#QuantTrading", "#CryptoDoubler",
            "#ForexTrading", "#GoldInvestment", "#InvestmentGroup",
            "#SideHustle", "#WorkFromHome", "#DataEntryJobs", "#RemoteWork"
        ],
        "urgency_keywords": [
            "limited", "urgent", "act now", "hurry", "expires", "today only",
            "last chance", "don't miss"
        ]
    }
}

class TextFeatureExtractor:
    
    def __init__(self):
        self.scam_keywords = self._build_keyword_set()
        self.urgency_patterns = self._build_urgency_patterns()
        
    def _build_keyword_set(self) -> Dict[str, set]:
        keywords = {}
        for category, indicators in SCAM_INDICATORS.items():
            keywords[category] = set(indicators["keywords"]) | set(indicators["hashtags"])
        return keywords
    
    def _build_urgency_patterns(self) -> List[str]:
        return SCAM_INDICATORS["finance_crypto"]["urgency_keywords"]
    
    def extract_features(self, ad_text: str, metadata: Dict[str, Any]) -> Dict[str, float]:
        text_lower = ad_text.lower()
        features = {}
    
        features['ecommerce_keyword_density'] = self._keyword_density(text_lower, 'ecommerce')
        features['finance_keyword_density'] = self._keyword_density(text_lower, 'finance_crypto')
        features['urgency_score'] = self._urgency_score(text_lower)
        
        features['text_length'] = len(ad_text)
        features['avg_word_length'] = np.mean([len(w) for w in ad_text.split()])
        features['uppercase_ratio'] = sum(1 for c in ad_text if c.isupper()) / max(len(ad_text), 1)
        features['exclamation_count'] = ad_text.count('!')
        features['question_count'] = ad_text.count('?')
        features['emoji_count'] = self._count_emojis(ad_text)
        
        # suspicious punctuation
        features['excessive_punctuation'] = len(re.findall(r'[!?]{2,}', text_lower))
        features['all_caps_words'] = sum(1 for w in ad_text.split() if w.isupper() and len(w) > 1)
        
        if 'landing_url' in metadata:
            features.update(self._analyze_url(metadata['landing_url']))
        
        # suspicious contact
        features['suspicious_emails'] = self._count_suspicious_patterns(
            text_lower,
            SCAM_INDICATORS['ecommerce']['suspicious_emails']
        )
        features['payment_method_mentions'] = len(re.findall(
            r'\b(zelle|venmo|cash\s*app|bitcoin|ethereum|cryptocurrency)\b',
            text_lower
        ))
        
        features['has_giveaway'] = 1 if re.search(r'\bgiveaway\b|\bfree\b|\bcontest\b', text_lower) else 0
        features['has_limited_availability'] = 1 if any(
            pattern in text_lower for pattern in 
            ['limited', 'while supplies', 'first', 'only']
        ) else 0
        
        if 'created_date' in metadata:
            features['ad_age_days'] = (datetime.now() - metadata['created_date']).days
        
        return features
    
    def _keyword_density(self, text: str, category: str) -> float:
        # density of scam words in categories
        keywords = self.scam_keywords.get(category, set())
        if not keywords:
            return 0.0
        keyword_matches = sum(1 for kw in keywords if kw.lower() in text)
        word_count = len(text.split())
        return keyword_matches / max(word_count, 1)
    
    def _urgency_score(self, text: str) -> float:
        urgency_matches = sum(1 for pattern in self.urgency_patterns if pattern in text)
        return min(urgency_matches / 5.0, 1.0)
    
    def _count_emojis(self, text: str) -> int:
        # count emojis in text
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "]+",
            flags=re.UNICODE
        )
        return len(emoji_pattern.findall(text))
    
    def _analyze_url(self, url: str) -> Dict[str, float]:
        url_features = {}
        url_lower = url.lower()
        
        suspicious_exts = SCAM_INDICATORS['ecommerce']['suspicious_domains']
        url_features['suspicious_domain_extension'] = 1 if any(
            ext in url_lower for ext in suspicious_exts
        ) else 0
        
        url_shorteners = SCAM_INDICATORS['ecommerce']['suspicious_shorteners']
        url_features['url_shortener_used'] = 1 if any(
            s in url_lower for s in url_shorteners
        ) else 0
    
        url_features['url_length'] = len(url)
        url_features['excessive_url_length'] = 1 if len(url) > 100 else 0
        
        url_features['subdomain_count'] = url.count('.')
        
        return url_features
    
    def _count_suspicious_patterns(self, text: str, patterns: List[str]) -> int:
        # count occurrences of suspicious semantics and patterns
        return sum(1 for pattern in patterns if pattern in text)


# semantic features and embeddings

class SemanticFeatureExtractor:
    
    def __init__(self, use_transformers: bool = True):
        self.use_transformers = use_transformers and TRANSFORMERS_AVAILABLE
        
        if self.use_transformers:
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            self.zero_shot = hf_pipeline("zero-shot-classification", 
                                          model="distilbert-base-uncased-mnli")
        
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        # convert text to semantic embeddings
        if self.use_transformers:
            return self.model.encode(texts, show_progress_bar=False)
        else:
            # fall back is to use TF-IDF
            vectorizer = TfidfVectorizer(max_features=300)
            return vectorizer.fit_transform(texts).toarray()
    
    def classify_ad_type(self, ad_text: str) -> Dict[str, float]:
        if not self.use_transformers:
            return {}
        
        candidate_labels = [
            "ecommerce scam with discounts and luxury items",
            "cryptocurrency or financial investment scam",
            "legitimate advertisement",
            "job/work-from-home scam"
        ]
        
        result = self.zero_shot(ad_text, candidate_labels, multi_class=True)
        return {f"prob_{label.replace(' ', '_')}": score 
                for label, score in zip(result['labels'], result['scores'])}
    
    def topic_modeling(self, texts: List[str], n_topics: int = 3) -> Tuple[np.ndarray, List[List[str]]]:
        vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(texts)
        
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
        lda.fit(tfidf_matrix)
        
        feature_names = vectorizer.get_feature_names_out()
        top_words_per_topic = [
            [feature_names[i] for i in topic.argsort()[-5:]]
            for topic in lda.components_
        ]
        
        doc_topic_dist = lda.transform(tfidf_matrix)
        return doc_topic_dist, top_words_per_topic

# ML pipeline

class ScamAdClassifier:
    
    def __init__(self, use_semantic_features: bool = True):
        self.text_extractor = TextFeatureExtractor()
        self.semantic_extractor = SemanticFeatureExtractor(use_transformers=use_semantic_features)
        self.classifier = None
        self.feature_names = []
        self.scaler = StandardScaler()
        
    def prepare_training_data(self, 
                             ads: List[Dict[str, Any]], 
                             labels: List[int]) -> Tuple[np.ndarray, List[str]]:
        all_features = []
        
        for ad in ads:
            ad_text = ad.get('text', '')
            ad_metadata = ad.get('metadata', {})
            
            # Extract text-based features
            text_features = self.text_extractor.extract_features(ad_text, ad_metadata)
            
            # Extract semantic features
            semantic_features = self.semantic_extractor.classify_ad_type(ad_text)
            
            # Combine all features
            combined_features = {**text_features, **semantic_features}
            all_features.append(combined_features)
        
        # Convert to DataFrame for easier handling
        feature_df = pd.DataFrame(all_features)
        feature_df = feature_df.fillna(0)
        
        self.feature_names = feature_df.columns.tolist()
        return feature_df.values, self.feature_names
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, model_type: str = 'rf'):
        # Scale features
        X_scaled = self.scaler.fit_transform(X_train)
        
        # Select model
        if model_type == 'rf':
            self.classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gb':
            self.classifier = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        else:  # lr
            self.classifier = LogisticRegression(
                max_iter=1000,
                class_weight='balanced',
                random_state=42
            )
        
        self.classifier.fit(X_scaled, y_train)
        print(f"Model trained with {model_type} classifier")
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict scam probability for new ads
        
        Returns:
            (predictions, probabilities)
        """
        X_scaled = self.scaler.transform(X)
        predictions = self.classifier.predict(X_scaled)
        
        if hasattr(self.classifier, 'predict_proba'):
            probabilities = self.classifier.predict_proba(X_scaled)[:, 1]
        else:
            probabilities = self.classifier.decision_function(X_scaled)
        
        return predictions, probabilities
    
    def get_feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        if not hasattr(self.classifier, 'feature_importances_'):
            return pd.DataFrame()
        
        importances = self.classifier.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return feature_importance.head(top_n)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        predictions, probabilities = self.predict(X_test)
        
        metrics = {
            'classification_report': classification_report(y_test, predictions),
            'confusion_matrix': confusion_matrix(y_test, predictions),
            'roc_auc_score': roc_auc_score(y_test, probabilities)
        }
        
        return metrics


class ScamAdAnalysisPipeline:
    """Complete end-to-end pipeline for scam ad analysis"""
    
    def __init__(self):
        self.classifier = ScamAdClassifier(use_semantic_features=TRANSFORMERS_AVAILABLE)
        self.results = []
    
    def process_ads(self, ads: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Process ads and return predictions with confidence scores
        
        Args:
            ads: List of ad dicts with 'text' and 'metadata' keys
            
        Returns:
            DataFrame with predictions and feature breakdown
        """
        all_results = []
        
        for idx, ad in enumerate(ads):
            ad_text = ad.get('text', '')
            ad_metadata = ad.get('metadata', {})
            
            text_features = self.classifier.text_extractor.extract_features(
                ad_text, ad_metadata
            )
            semantic_features = self.classifier.semantic_extractor.classify_ad_type(ad_text)
            
            combined_features = {**text_features, **semantic_features}
            feature_vector = np.array([[combined_features.get(fname, 0) 
                                       for fname in self.classifier.feature_names]])
            
            # Get prediction
            if self.classifier.classifier:
                prediction, probability = self.classifier.predict(feature_vector)
                pred_label = 'LIKELY SCAM' if prediction[0] == 1 else 'LEGITIMATE'
                scam_confidence = probability[0]
            else:
                pred_label = 'NEEDS_TRAINING'
                scam_confidence = None
            
            result = {
                'ad_id': idx,
                'text_snippet': ad_text[:100],
                'prediction': pred_label,
                'scam_confidence': scam_confidence,
                **{f'feat_{k}': v for k, v in list(text_features.items())[:5]}  # Top 5 features
            }
            
            all_results.append(result)
        
        return pd.DataFrame(all_results)
    
    def generate_report(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        scam_count = (results_df['prediction'] == 'LIKELY SCAM').sum()
        
        return {
            'total_ads_analyzed': len(results_df),
            'scam_ads_detected': scam_count,
            'scam_percentage': (scam_count / len(results_df)) * 100 if len(results_df) > 0 else 0,
            'avg_confidence': results_df['scam_confidence'].mean() if 'scam_confidence' in results_df.columns else None,
            'high_confidence_scams': (results_df['scam_confidence'] > 0.8).sum() if 'scam_confidence' in results_df.columns else 0
        }


def example_usage():
    """Demonstrate how to use the pipeline"""
    
    # Sample data (in practice, scraped from Meta/Google Ad Libraries)
    sample_ads = [
        {
            'text': 'EXCLUSIVE: Limited time only! 90% OFF designer handbags! '
                   'Only for first 100 customers. Zelle/VenMo only. Don\'t miss!!! '
                   'bit.ly/exclusive-sale',
            'metadata': {'landing_url': 'designer-outlet.xyz/shop', 'created_date': datetime.now()}
        },
        {
            'text': 'Join our WhatsApp group for guaranteed 50% daily returns on crypto. '
                   'Verified traders. Bitcoin wallet setup included. Limited slots!',
            'metadata': {'landing_url': 'crypto-profit.site/join', 'created_date': datetime.now()}
        },
        {
            'text': 'Spring collection now available! Shop our latest styles from top designers. '
                   'Free shipping on orders over $50. Use code SPRING25. '
                   'Visit our official website today.',
            'metadata': {'landing_url': 'https://www.example-designer.com/spring', 'created_date': datetime.now()}
        }
    ]
    
    # Initialize pipeline
    pipeline = ScamAdAnalysisPipeline()
    
    # Process ads
    results = pipeline.process_ads(sample_ads)
    print("\n=== PREDICTION RESULTS ===")
    print(results)
    
    # Generate report
    report = pipeline.generate_report(results)
    print("\n=== ANALYSIS REPORT ===")
    print(f"Total Ads Analyzed: {report['total_ads_analyzed']}")
    print(f"Scam Ads Detected: {report['scam_ads_detected']}")
    print(f"Scam Percentage: {report['scam_percentage']:.1f}%")


if __name__ == "__main__":
    print("Scam Ad Analysis Framework Ready")
    print("Key Components:")
    print("- TextFeatureExtractor: Keyword matching, URL analysis, engagement bait")
    print("- SemanticFeatureExtractor: Embeddings, zero-shot classification, topic modeling")
    print("- ScamAdClassifier: ML model training and inference")
    print("- ScamAdAnalysisPipeline: End-to-end orchestration")
