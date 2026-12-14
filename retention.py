"""Business heuristics for discussion, independent of the model threshold."""
import pandas as pd

# The onboarding and pricing cutoffs are illustrative business rules.
RULES = {
    "tenure": (lambda v: v <= 12, "Offer a personalized onboarding call during the first year."),
    "Contract": (lambda v: v == "Month-to-month", "Compare flexible and longer-term plans with a suitable incentive."),
    "MonthlyCharges": (lambda v: v >= 80, "Review monthly charges of $80 or more for better-value packages."),
    "InternetService": (lambda v: v == "Fiber optic", "Check connection quality and satisfaction with fiber service."),
    "TechSupport": (lambda v: v == "No", "Offer a technical support consultation."),
    "OnlineSecurity": (lambda v: v == "No", "Discuss optional security services that fit the customer's needs."),
    "PaymentMethod": (lambda v: v == "Electronic check", "Offer a choice of convenient alternative payment methods."),
}


def recommend(profile: pd.Series, effects: pd.Series) -> list[tuple[str, str]]:
    """Rank matching, actionable rules by positive contribution only."""
    return [(name, RULES[name][1]) for name, effect in effects.sort_values(ascending=False).items()
            if name in RULES and effect > 0 and RULES[name][0](profile[name])]
