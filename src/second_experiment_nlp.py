"""Counterfactual tests for vocabulary and IDF leakage on the UCI SMS collection."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from platform import python_version

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "SMSSpamCollection"
CLASSES = ("ham", "spam")
PROBE = "zzcounterfactualprobezz"
ATOL = 1e-12  # Absolute tolerance for float64 IDFs of order 1 to 10.
HASHES = {
    "breast_cancer_wisconsin.csv": "75a1d74a59df9cb0a78ecc0a36085bf8a85239557f178d3b8d758e88b26416e1",
    "first_experiment.py": "89784fa5a21a7b7afe0eac027c1a8fb5445eb200a78c3896a3ba369ca7843b46",
    "first_experiment_output.txt": "4378e40e3ffd4aa54916ed70c812623df986c4c64db78331cd86a6c52c01c4ff",
    "SMSSpamCollection": "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d",
}


def file_hashes():
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in HASHES}


def require(condition, message):
    """Keep the checks behind the published validation result active under python -O."""
    if not condition:
        raise ValueError(message)


def counts(labels):
    frequencies = Counter(labels)
    return f"ham={frequencies['ham']}, spam={frequencies['spam']}"


def load_sms(path):
    groups = defaultdict(Counter)
    invalid = Counter()
    rows = 0
    with path.open(encoding="utf-8") as source:
        for line in source:
            rows += 1
            # Only remove the record terminator. Preserve spaces, case and internal tabs.
            label, separator, text = line.removesuffix("\n").partition("\t")
            if not separator:
                invalid["missing separator"] += 1
            elif not label.strip() or not text.strip():
                invalid["empty field"] += 1
            elif label not in CLASSES:
                invalid["unknown label"] += 1
            else:
                groups[text][label] += 1

    raw = Counter()
    conflicts = conflict_rows = repeats = repeated_groups = 0
    texts, labels = [], []
    for text, frequencies in groups.items():
        raw.update(frequencies)
        size = sum(frequencies.values())
        repeats += size - 1
        repeated_groups += size > 1
        if len(frequencies) > 1:
            conflicts += 1
            conflict_rows += size
        else:
            texts.append(text)
            labels.append(next(iter(frequencies)))

    require(rows == sum(invalid.values()) + sum(raw.values()), "SMS row counts do not reconcile.")
    require(len(texts) == len(set(texts)) == len(groups) - conflicts, "Inconsistent deduplication.")
    print("Dataset: SMS Spam Collection, Almeida and Gómez Hidalgo, UCI, CC BY 4.0")
    print("Source: https://doi.org/10.24432/C5CC84")
    print(f"UTF-8 label<TAB>text | rows={rows} | valid={sum(raw.values())} ({counts(raw)})")
    print(f"Invalid rows={sum(invalid.values())}: missing separator={invalid['missing separator']}, "
          f"empty label/text={invalid['empty field']}, unknown label={invalid['unknown label']}")
    print(f"Repeated exact-text groups={repeated_groups} | occurrences beyond first={repeats}")
    print(f"Conflicting text groups={conflicts} | all rows in those groups excluded={conflict_rows}")
    print(f"Cleaned: {len(texts)} ({counts(labels)}); first occurrence per unambiguous text")
    return tuple(texts), tuple(labels)


def fit_and_predict(train, y_train, test, leaky):
    """Refit both stages from scratch. Test labels are never passed here."""
    vectorizer = TfidfVectorizer(smooth_idf=True)
    classifier = LogisticRegression(max_iter=2000, random_state=42)
    model = make_pipeline(vectorizer, classifier)
    if leaky:
        vectorizer.fit(train + test)
        classifier.fit(vectorizer.transform(train), y_train)
    else:
        model.fit(train, y_train)
    predictions = model.predict(test)
    require(predictions.shape == (len(test),) and set(predictions) <= set(CLASSES),
            "Unexpected prediction count or class.")
    return vectorizer, predictions


def print_metrics(y_test, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, average="binary", pos_label="spam", zero_division=0
    )
    matrix = confusion_matrix(y_test, predicted, labels=CLASSES)
    require(matrix.sum() == len(y_test), "The confusion matrix does not cover the test set.")
    print(f"accuracy={accuracy_score(y_test, predicted):.8f}, spam precision={precision:.8f}, "
          f"recall={recall:.8f}, F1={f1:.8f}")
    print(f"Confusion matrix (rows=true, columns=predicted; ham, spam): {matrix.tolist()}")


def vocabulary_test(train, y_train, test, analyze):
    print("\nExperiment 2.1 - vocabulary")
    if not test:
        print("Inconclusive: no held-out message for the probe.")
        return False
    if analyze(PROBE) != [PROBE] or any(PROBE in analyze(s) for s in train + test):
        print("Inconclusive: probe is not a single novel token.")
        return False
    changed = (test[0] + " " + PROBE,) + test[1:]
    if analyze(changed[0]) != analyze(test[0]) + [PROBE]:
        print("Inconclusive: the edited message did not gain exactly the planned token.")
        return False
    print(f"Novel analyzer token={PROBE}; appended only to the first held-out message.")
    controls = []
    for leaky in (False, True):
        before, _ = fit_and_predict(train, y_train, test, leaky)
        after, _ = fit_and_predict(train, y_train, changed, leaky)
        a, b = set(before.get_feature_names_out()), set(after.get_feature_names_out())
        added, removed = b - a, a - b
        print(f"{mode(leaky)}: size {len(a)} -> {len(b)}, added={sorted(added)}, "
              f"removed={sorted(removed)}, symmetric difference={len(a ^ b)}")
        print(f"  Probe present: {PROBE in a} -> {PROBE in b}")
        expected = {PROBE} if leaky else set()
        controls.append(PROBE not in a and added == expected and not removed)
    return report_controls(controls)


def idf_test(train, y_train, test, analyze):
    print("\nExperiment 2.2 - IDF (original split, no vocabulary probe)")
    train_df = Counter(token for s in train for token in set(analyze(s)))
    test_tokens = [set(analyze(s)) for s in test]
    test_df = Counter(token for tokens in test_tokens for token in tokens)
    # Highest training DF first; ties are broken lexicographically.
    ordered = sorted(train_df, key=lambda t: (-train_df[t], t))
    term = next((t for t in ordered if test_df[t] < len(test)), None)
    if term is None:
        print("Inconclusive: no eligible training term.")
        return False

    changed = tuple(s if term in tokens else s + " " + term
                    for s, tokens in zip(test, test_tokens))
    df_after = sum(term in analyze(s) for s in changed)
    edits = sum(a != b for a, b in zip(test, changed))
    if len(changed) != len(test) or df_after != len(test) or not (df_after - test_df[term] == edits > 0):
        print("Inconclusive: the edits did not produce the planned document-frequency increase.")
        return False
    print(f"Term={term!r}, train DF={train_df[term]}, test DF={test_df[term]} -> {df_after}, "
          f"edited documents={edits}")
    print(f"Smoothed IDF = 1 + ln((1 + n)/(1 + df)); atol={ATOL:g}, rtol=0")

    controls = []
    for leaky in (False, True):
        before, _ = fit_and_predict(train, y_train, test, leaky)
        after, _ = fit_and_predict(train, y_train, changed, leaky)
        a = dict(zip(before.get_feature_names_out(), before.idf_, strict=True))
        b = dict(zip(after.get_feature_names_out(), after.idf_, strict=True))
        same_vocab = a.keys() == b.keys()
        print(f"{mode(leaky)}: identical vocabulary={same_vocab} ({len(a)} -> {len(b)})")
        if not same_vocab or term not in a:
            print("  Inconclusive: feature names do not support the planned comparison.")
            controls.append(False)
            continue
        delta = {t: abs(a[t] - b[t]) for t in a}
        n = len(train) + (len(test) if leaky else 0)
        df_a = train_df[term] + (test_df[term] if leaky else 0)
        df_b = train_df[term] + (df_after if leaky else 0)
        expected = 1 + np.log((1 + n) / (1 + np.array([df_a, df_b])))
        matches = np.allclose([a[term], b[term]], expected, atol=ATOL, rtol=0)
        changed_terms = {t for t in delta if delta[t] > ATOL}
        print(f"  Fit n={n}, fit DF={df_a} -> {df_b}, measured IDF={a[term]:.12f} -> {b[term]:.12f}")
        print(f"  Formula IDF={expected[0]:.12f} -> {expected[1]:.12f}, match={matches}")
        print(f"  Max absolute IDF change={max(delta.values()):.12f}, changed terms={sorted(changed_terms)}")
        controls.append(matches and changed_terms == ({term} if leaky else set()))
    return report_controls(controls)


def mode(leaky):
    return "Leaky" if leaky else "Clean"


def report_controls(controls):
    clean_ok, leaky_ok = controls
    print(f"Negative control (clean invariant)={clean_ok}, positive control (leaky responds)={leaky_ok}")
    print("Verification:", "verified for this intervention" if all(controls) else "inconclusive")
    return all(controls)


def main():
    observed_hashes = file_hashes()
    require(observed_hashes == HASHES, "An input differs from the recorded experiment.")
    print(f"Python {python_version()} | NumPy {np.__version__} | scikit-learn {sklearn.__version__}")
    for name, digest in observed_hashes.items():
        print(f"SHA-256 {name}: {digest}")
    texts, labels = load_sms(DATA)
    indices = np.arange(len(texts))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=labels)
    original_train_idx, original_test_idx = train_idx.copy(), test_idx.copy()
    require(set(train_idx).isdisjoint(test_idx), "Train and test indices overlap.")
    require(np.array_equal(np.sort(np.r_[train_idx, test_idx]), indices), "Incomplete split.")
    train = tuple(texts[i] for i in train_idx)
    test = tuple(texts[i] for i in test_idx)
    y_train = tuple(labels[i] for i in train_idx)
    y_test = tuple(labels[i] for i in test_idx)
    require(set(train).isdisjoint(test), "An original message occurs in both partitions.")
    print(f"Stratified 80/20 split, seed=42: train={len(train)} ({counts(y_train)}), "
          f"test={len(test)} ({counts(y_test)})")

    print("\nClassification on original held-out messages")
    for leaky in (False, True):
        print(mode(leaky))
        _, predicted = fit_and_predict(train, y_train, test, leaky)
        print_metrics(y_test, predicted)

    analyze = TfidfVectorizer().build_analyzer()
    vocab_ok = vocabulary_test(train, y_train, test, analyze)
    idf_ok = idf_test(train, y_train, test, analyze)

    require(np.array_equal(train_idx, original_train_idx) and np.array_equal(test_idx, original_test_idx),
            "The split indices changed.")
    require(train == tuple(texts[i] for i in train_idx) and test == tuple(texts[i] for i in test_idx),
            "The original messages changed.")
    require(y_train == tuple(labels[i] for i in train_idx) and y_test == tuple(labels[i] for i in test_idx),
            "The original labels changed.")
    require(file_hashes() == observed_hashes, "An input file changed during the experiment.")
    print("\nValidation passed: fixed disjoint indices, zero exact-text overlap, unchanged original")
    print("texts and labels, valid predictions at every fit, all four file hashes unchanged.")
    if vocab_ok and idf_ok:
        print("Conclusion: only the full-corpus fit responded in vocabulary and IDF to the respective")
        print("test-only interventions. This verifies the two tested dependencies on this split.")
    else:
        print("Conclusion: verification inconclusive for at least one intervention.")


if __name__ == "__main__":
    main()
