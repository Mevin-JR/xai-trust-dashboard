"""Study question logic shared by the app and the tests."""
import random


def top_factors(case: dict) -> tuple[str, str]:
    """The most influential factor according to SHAP and according to LIME (they can differ)."""
    shap_top = max(case["shap"], key=lambda f: abs(case["shap"][f]))
    lime_top = max(case["lime"], key=lambda r: abs(r["weight"]))["feature"]
    return shap_top, lime_top


def factor_options(case: dict) -> tuple[list[str], str, str]:
    """Four options for 'which factor mattered most?': SHAP's and LIME's top factors plus low-ranked distractors,
    in a fixed shuffled order per case, so an answer can be scored against the explanation that was shown."""
    shap_top, lime_top = top_factors(case)
    ranked = sorted(case["shap"], key=lambda f: abs(case["shap"][f]), reverse=True)
    correct = list(dict.fromkeys([shap_top, lime_top]))
    rng = random.Random(case["id"])
    options = correct + rng.sample([f for f in ranked[4:] if f not in correct], 4 - len(correct))
    rng.shuffle(options)
    return options, shap_top, lime_top
