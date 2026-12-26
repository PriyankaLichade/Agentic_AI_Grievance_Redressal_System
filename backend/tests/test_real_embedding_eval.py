"""Opt-in real-model evaluation: RUN_REAL_EMBEDDING_EVAL=1 pytest -s."""
import os
from dataclasses import dataclass

import pytest

from app.core import config
from app.core.memory import (
    LocalE5Embedder,
    _cosine_similarity,
    _keyword_similarity,
)


@dataclass(frozen=True)
class Pair:
    case_id: str
    language: str
    split: str
    left: str
    right: str
    same_problem: bool
    same_place: bool = True
    same_category: bool = True
    within_window: bool = True
    location_verified: bool = True
    age_days: int = 1

    @property
    def duplicate(self) -> bool:
        return (
            self.same_problem
            and self.same_place
            and self.same_category
            and self.within_window
            and self.location_verified
        )


PAIRS = [
    Pair("en-train-water-same", "English", "train",
         "The taps in Ward 4 have had no water since yesterday.",
         "There has been no running water from the taps in Ward 4 since yesterday.",
         True),
    Pair("en-train-water-same-week", "English", "train",
         "The taps in Ward 4 have had no water since yesterday.",
         "The Ward 4 taps have stopped supplying water.",
         True, age_days=7),
    Pair("en-train-water-bill", "English", "train",
         "The taps in Ward 4 have had no water since yesterday.",
         "The water meter is broken and the bill is incorrect in Ward 4.",
         False),
    Pair("en-train-water-other-place", "English", "train",
         "No tap water has reached our street since yesterday in Ward 4.",
         "The taps have had no running water since yesterday in Ward 9.",
         True, same_place=False),
    Pair("en-train-road-same", "English", "train",
         "Several deep potholes are damaging vehicles on the road near Ward 4 school.",
         "The road near the Ward 4 school has multiple large potholes.",
         True),
    Pair("en-train-road-blocked", "English", "train",
         "Several deep potholes are damaging vehicles on the road near Ward 4 school.",
         "A fallen tree blocks the road near Ward 4 school and traffic cannot pass.",
         False),
    Pair("en-held-road-different", "English", "heldout",
         "Several deep potholes are damaging vehicles on the road near Ward 4 school.",
         "The Ward 4 road is blocked by a fallen tree, so vehicles cannot pass.",
         False),
    Pair("en-held-road-same", "English", "heldout",
         "Several deep potholes are damaging vehicles on the road near Ward 4 school.",
         "There are several deep potholes on the road in front of the Ward 4 school.",
         True),
    Pair("en-held-road-other-place", "English", "heldout",
         "There are deep potholes on the Ward 4 main road.",
         "The Ward 9 main road has several deep potholes.",
         True, same_place=False),
    Pair("en-held-cross-category", "English", "heldout",
         "Several deep potholes are damaging vehicles on the road near Ward 4 school.",
         "The same road near Ward 4 school has several large potholes.",
         True, same_category=False),
    Pair("en-held-time-gate", "English", "heldout",
         "Several deep potholes are damaging vehicles on the road near Ward 4 school.",
         "The road near the Ward 4 school has multiple large potholes.",
         True, within_window=False),

    Pair("mr-train-water-same", "Marathi", "train",
         "वॉर्ड ४ मध्ये कालपासून नळाला पाणी येत नाही.",
         "वॉर्ड ४ चा नळपुरवठा कालपासून बंद आहे.",
         True),
    Pair("mr-train-water-same-week", "Marathi", "train",
         "वॉर्ड ४ मध्ये कालपासून नळाला पाणी येत नाही.",
         "वॉर्ड ४ च्या नळातून पाणीपुरवठा होत नाही.",
         True, age_days=7),
    Pair("mr-train-water-bill", "Marathi", "train",
         "वॉर्ड ४ मध्ये कालपासून नळाला पाणी येत नाही.",
         "वॉर्ड ४ चे पाणी बिल चुकीचे आले आहे आणि मीटरही खराब आहे.",
         False),
    Pair("mr-train-water-other-place", "Marathi", "train",
         "वॉर्ड ४ मध्ये नळाला पाणी येत नाही.",
         "वॉर्ड ९ मध्ये नळाचा पाणीपुरवठा बंद आहे.",
         True, same_place=False),
    Pair("mr-train-road-same", "Marathi", "train",
         "वॉर्ड ४ च्या शाळेजवळील रस्त्यावर मोठे खड्डे पडले आहेत.",
         "वॉर्ड ४ मधील शाळेजवळच्या रस्त्यावर अनेक खोल खड्डे आहेत.",
         True),
    Pair("mr-train-road-blocked", "Marathi", "train",
         "वॉर्ड ४ च्या शाळेजवळील रस्त्यावर मोठे खड्डे पडले आहेत.",
         "वॉर्ड ४ च्या शाळेजवळ झाड पडल्याने रस्ता बंद झाला आहे.",
         False),
    Pair("mr-held-road-different", "Marathi", "heldout",
         "वॉर्ड ४ च्या शाळेजवळील रस्त्यावर मोठे खड्डे पडले आहेत.",
         "वॉर्ड ४ च्या रस्त्यावर झाड पडल्यामुळे वाहतूक बंद झाली आहे.",
         False),
    Pair("mr-held-road-same", "Marathi", "heldout",
         "वॉर्ड ४ च्या शाळेजवळील रस्त्यावर मोठे खड्डे पडले आहेत.",
         "शाळेसमोरील वॉर्ड ४ च्या रस्त्यावर अनेक खोल खड्डे आहेत.",
         True),
    Pair("mr-held-road-other-place", "Marathi", "heldout",
         "वॉर्ड ४ च्या मुख्य रस्त्यावर मोठे खड्डे आहेत.",
         "वॉर्ड ९ च्या मुख्य रस्त्यावर अनेक मोठे खड्डे आहेत.",
         True, same_place=False),
    Pair("mr-held-location-unverified", "Marathi", "heldout",
         "वॉर्ड ४ च्या मुख्य रस्त्यावर मोठे खड्डे आहेत.",
         "वॉर्ड ४ च्या मुख्य रस्त्यावर अनेक मोठे खड्डे आहेत.",
         True, location_verified=False),
    Pair("mr-held-time-gate", "Marathi", "heldout",
         "वॉर्ड ४ च्या शाळेजवळील रस्त्यावर मोठे खड्डे पडले आहेत.",
         "वॉर्ड ४ मधील शाळेजवळच्या रस्त्यावर अनेक खोल खड्डे आहेत.",
         True, within_window=False),

    Pair("hi-train-water-same", "Hindi", "train",
         "वार्ड ४ में कल से नल में पानी नहीं आ रहा है।",
         "वार्ड ४ की नल जलापूर्ति कल से बंद पड़ी है।",
         True),
    Pair("hi-train-water-same-week", "Hindi", "train",
         "वार्ड ४ में कल से नल में पानी नहीं आ रहा है।",
         "वार्ड ४ के नलों से पानी की सप्लाई नहीं हो रही है।",
         True, age_days=7),
    Pair("hi-train-water-bill", "Hindi", "train",
         "वार्ड ४ में कल से नल में पानी नहीं आ रहा है।",
         "वार्ड ४ का पानी का बिल गलत है और मीटर खराब है।",
         False),
    Pair("hi-train-water-other-place", "Hindi", "train",
         "वार्ड ४ में नल का पानी बंद है।",
         "वार्ड ९ में नल से पानी नहीं आ रहा है।",
         True, same_place=False),
    Pair("hi-train-road-same", "Hindi", "train",
         "वार्ड ४ के स्कूल के पास सड़क पर बड़े गड्ढे हैं।",
         "वार्ड ४ में स्कूल के नजदीक सड़क पर कई गहरे गड्ढे पड़ गए हैं।",
         True),
    Pair("hi-train-road-blocked", "Hindi", "train",
         "वार्ड ४ के स्कूल के पास सड़क पर बड़े गड्ढे हैं।",
         "वार्ड ४ के स्कूल के पास पेड़ गिरने से सड़क बंद हो गई है।",
         False),
    Pair("hi-held-road-different", "Hindi", "heldout",
         "वार्ड ४ के स्कूल के पास सड़क पर बड़े गड्ढे हैं।",
         "वार्ड ४ की सड़क पेड़ गिरने से बंद हो गई है।",
         False),
    Pair("hi-held-road-same", "Hindi", "heldout",
         "वार्ड ४ के स्कूल के पास सड़क पर बड़े गड्ढे हैं।",
         "वार्ड ४ स्कूल के सामने वाली सड़क पर कई गहरे गड्ढे हैं।",
         True),
    Pair("hi-held-road-other-place", "Hindi", "heldout",
         "वार्ड ४ की मुख्य सड़क पर गहरे गड्ढे हैं।",
         "वार्ड ९ की मुख्य सड़क पर कई गहरे गड्ढे हैं।",
         True, same_place=False),
    Pair("hi-held-cross-category", "Hindi", "heldout",
         "वार्ड ४ के स्कूल के पास सड़क पर बड़े गड्ढे हैं।",
         "वार्ड ४ के स्कूल के पास वाली सड़क पर बड़े गड्ढे हैं।",
         True, same_category=False),
    Pair("hi-held-time-gate", "Hindi", "heldout",
         "वार्ड ४ के स्कूल के पास सड़क पर बड़े गड्ढे हैं।",
         "वार्ड ४ में स्कूल के नजदीक सड़क पर कई गहरे गड्ढे पड़ गए हैं।",
         True, within_window=False),

    Pair("ro-train-water-same", "Romanised", "train",
         "Ward 4 mein kal se nal ka paani nahi aa raha hai.",
         "Kal se Ward 4 ki nal water supply band padi hai.",
         True),
    Pair("ro-train-water-same-week", "Romanised", "train",
         "Ward 4 mein kal se nal ka paani nahi aa raha hai.",
         "Ward 4 ke nalon mein water supply nahi aa rahi hai.",
         True, age_days=7),
    Pair("ro-train-water-bill", "Romanised", "train",
         "Ward 4 mein kal se nal ka paani nahi aa raha hai.",
         "Ward 4 ka paani bill galat hai aur meter kharab hai.",
         False),
    Pair("ro-train-water-other-place", "Romanised", "train",
         "Ward 4 mein nal ka paani band hai.",
         "Ward 9 mein nal se paani nahi aa raha hai.",
         True, same_place=False),
    Pair("ro-train-road-same", "Romanised", "train",
         "Ward 4 school ke paas road par bade potholes hain.",
         "Ward 4 ke school wali sadak par kai gehre gaddhe ho gaye hain.",
         True),
    Pair("ro-train-road-blocked", "Romanised", "train",
         "Ward 4 school ke paas road par bade potholes hain.",
         "Ward 4 school ke paas ped girne se road band ho gayi hai.",
         False),
    Pair("ro-held-road-different", "Romanised", "heldout",
         "Ward 4 school ke paas road par bade potholes hain.",
         "Ped girne ki wajah se Ward 4 ki road band ho gayi hai.",
         False),
    Pair("ro-held-road-same", "Romanised", "heldout",
         "Ward 4 school ke paas road par bade potholes hain.",
         "Ward 4 school ke saamne wali sadak par kai gehre gaddhe hain.",
         True),
    Pair("ro-held-road-other-place", "Romanised", "heldout",
         "Ward 4 ki main road par gehre gaddhe hain.",
         "Ward 9 ki main road par kai gehre gaddhe pade hain.",
         True, same_place=False),
    Pair("ro-held-cross-category", "Romanised", "heldout",
         "Ward 4 school ke paas road par bade potholes hain.",
         "Ward 4 school ke paas wali road par bade gaddhe hain.",
         True, same_category=False),
    Pair("ro-held-time-gate", "Romanised", "heldout",
         "Ward 4 school ke paas road par bade potholes hain.",
         "Ward 4 ke school wali sadak par kai gehre gaddhe ho gaye hain.",
         True, within_window=False),
]


def _metrics(rows: list[tuple[Pair, float]], threshold: float, label: str):
    tp = sum(score >= threshold and getattr(pair, label) for pair, score in rows)
    fp = sum(score >= threshold and not getattr(pair, label) for pair, score in rows)
    fn = sum(score < threshold and getattr(pair, label) for pair, score in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_positives = [
        pair.case_id
        for pair, score in rows
        if score >= threshold and not getattr(pair, label)
    ]
    return precision, recall, f1, false_positives


def _candidate_thresholds(rows: list[tuple[Pair, float]]) -> list[float]:
    values = sorted({
        score for _, score in rows
        if 0.0 <= score <= 1.0
    })
    if not values:
        return [1.0]
    midpoints = [
        (left + right) / 2
        for left, right in zip(values, values[1:])
    ]
    return sorted({0.0, 1.0, *values, *midpoints})


def _calibrate(
    rows: list[tuple[Pair, float]],
    label: str,
    *,
    precision_first: bool,
) -> float:
    candidates = _candidate_thresholds(rows)
    results = [
        (threshold, *_metrics(rows, threshold, label)[:3])
        for threshold in candidates
    ]
    if precision_first:
        safe = [row for row in results if row[1] == 1.0 and row[2] > 0]
        if safe:
            return max(safe, key=lambda row: (row[2], row[1], row[0]))[0]
    return max(results, key=lambda row: (row[3], row[1], row[0]))[0]


@pytest.mark.skipif(
    os.getenv("RUN_REAL_EMBEDDING_EVAL") != "1",
    reason="Set RUN_REAL_EMBEDDING_EVAL=1 to load the real multilingual model.",
)
def test_real_multilingual_embedding_calibration():
    embedder = LocalE5Embedder(config.MEMORY_EMBEDDING_MODEL)
    query_vectors = embedder.embed_queries([pair.left for pair in PAIRS])
    passage_vectors = embedder.embed_passages([pair.right for pair in PAIRS])
    semantic = [
        _cosine_similarity(query, passage)
        for query, passage in zip(query_vectors, passage_vectors, strict=True)
    ]
    retrieval = [
        0.85 * score + 0.15 * _keyword_similarity(pair.left, pair.right)
        for pair, score in zip(PAIRS, semantic, strict=True)
    ]
    train_indexes = [index for index, pair in enumerate(PAIRS) if pair.split == "train"]
    heldout_indexes = [
        index for index, pair in enumerate(PAIRS) if pair.split == "heldout"
    ]

    def candidate_allowed(pair: Pair) -> bool:
        return (
            pair.same_category
            and pair.within_window
            and (pair.same_place or not pair.location_verified)
        )

    def auto_group_allowed(pair: Pair) -> bool:
        return (
            pair.location_verified
            and pair.same_place
            and pair.same_category
            and pair.within_window
        )

    def combined_duplicate_score(pair: Pair, meaning: float) -> float:
        time_score = max(
            0.0, 1.0 - pair.age_days / config.DUPLICATE_WINDOW_DAYS
        )
        return (
            config.DUPLICATE_MEANING_WEIGHT * meaning
            + config.DUPLICATE_LOCATION_WEIGHT
            * float(auto_group_allowed(pair))
            + config.DUPLICATE_TIME_WEIGHT * time_score
        )

    meaning_train = [
        (PAIRS[index], semantic[index])
        for index in train_indexes
        if candidate_allowed(PAIRS[index])
    ]
    retrieval_train = [(PAIRS[index], retrieval[index]) for index in train_indexes]

    meaning_threshold = _calibrate(
        meaning_train, "same_problem", precision_first=False
    )
    review_score_train = [
        (
            pair,
            combined_duplicate_score(pair, score),
        )
        if score >= meaning_threshold
        else (pair, -1.0)
        for pair, score in meaning_train
    ]
    auto_score_train = [
        row for row in review_score_train if auto_group_allowed(row[0])
    ]
    review_threshold = _calibrate(
        review_score_train, "duplicate", precision_first=False
    )
    auto_group_threshold = _calibrate(
        auto_score_train, "duplicate", precision_first=True
    )
    retrieval_threshold = _calibrate(
        retrieval_train, "same_problem", precision_first=True
    )

    heldout_candidate_indexes = [
        index
        for index in heldout_indexes
        if candidate_allowed(PAIRS[index])
    ]
    heldout_meaning = [
        (PAIRS[index], semantic[index]) for index in heldout_candidate_indexes
    ]
    heldout_review = [
        (
            PAIRS[index],
            combined_duplicate_score(PAIRS[index], semantic[index]),
        )
        if semantic[index] >= meaning_threshold
        else (PAIRS[index], -1.0)
        for index in heldout_candidate_indexes
    ]
    heldout_auto = [
        row for row in heldout_review if auto_group_allowed(row[0])
    ]
    heldout_retrieval = [(PAIRS[index], retrieval[index]) for index in heldout_indexes]

    meaning_metrics = _metrics(
        heldout_meaning, meaning_threshold, "same_problem"
    )
    review_metrics = _metrics(heldout_review, review_threshold, "duplicate")
    auto_metrics = _metrics(heldout_auto, auto_group_threshold, "duplicate")
    retrieval_metrics = _metrics(
        heldout_retrieval, retrieval_threshold, "same_problem"
    )
    false_merges = []
    for pair, score in heldout_auto:
        if score >= auto_group_threshold and not pair.duplicate:
            false_merges.append(pair)

    print(f"REAL MODEL: {embedder.model_name}")
    print(f"Pairs: train={len(train_indexes)}, held-out={len(heldout_indexes)}")
    print(
        "Calibrated thresholds: "
        f"duplicate meaning={meaning_threshold:.4f}, "
        f"review score={review_threshold:.4f}, "
        f"auto-group score={auto_group_threshold:.4f}, "
        f"memory retrieval={retrieval_threshold:.4f}"
    )
    print(
        "Held-out duplicate-candidate meaning precision/recall: "
        f"{meaning_metrics[0]:.3f}/{meaning_metrics[1]:.3f}; "
        f"false positives={meaning_metrics[3]}"
    )
    print(
        "Held-out officer-review precision/recall: "
        f"{review_metrics[0]:.3f}/{review_metrics[1]:.3f}; "
        f"false positives={review_metrics[3]}"
    )
    print(
        "Held-out automatic-group precision/recall: "
        f"{auto_metrics[0]:.3f}/{auto_metrics[1]:.3f}; "
        f"false positives={auto_metrics[3]}"
    )
    print(
        "Held-out memory retrieval precision/recall: "
        f"{retrieval_metrics[0]:.3f}/{retrieval_metrics[1]:.3f}; "
        f"false positives={retrieval_metrics[3]}"
    )
    print(
        "Held-out false auto-merges: "
        + (
            ", ".join(pair.case_id for pair in false_merges)
            if false_merges else "none"
        )
    )
    print(
        "Held-out pairs excluded by unchanged location/time/category gates: "
        f"{len(heldout_indexes) - len(heldout_candidate_indexes)}"
    )
    print(
        "Held-out unverified-place candidates kept suggestion-only: "
        f"{sum(not PAIRS[index].location_verified for index in heldout_candidate_indexes)}"
    )
    for pair, semantic_score, retrieval_score in zip(
        PAIRS, semantic, retrieval, strict=True
    ):
        if pair.split == "heldout":
            print(
                f"HELDOUT {pair.case_id}: semantic={semantic_score:.4f}, "
                f"retrieval={retrieval_score:.4f}, "
                f"duplicate={pair.duplicate}, same_problem={pair.same_problem}"
            )
    print(
        "Language coverage: "
        + ", ".join(sorted({pair.language for pair in PAIRS}))
    )
    assert all(abs(sum(value * value for value in vector) - 1.0) < 1e-3
               for vector in query_vectors + passage_vectors)
