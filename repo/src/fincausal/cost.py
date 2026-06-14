from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class CostMatrix:
    """Financial costs assigned to classification outcomes."""
    false_positive: float
    false_negative: float
    true_positive: float = 0.0
    true_negative: float = 0.0
    currency: str = "GBP"

    def __post_init__(self):
        for name in ["false_positive", "false_negative", "true_positive", "true_negative"]:
            value = getattr(self, name)
            if not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValueError("currency must be a non-empty string.")

    @classmethod
    def from_dict(cls, values, currency="GBP"):
        return cls(
            false_positive=values.get("false_positive", values.get("FP", 0)),
            false_negative=values.get("false_negative", values.get("FN", 0)),
            true_positive=values.get("true_positive", values.get("TP", 0)),
            true_negative=values.get("true_negative", values.get("TN", 0)),
            currency=values.get("currency", currency),
        )

    def to_dict(self):
        return asdict(self)

    def as_confusion_costs(self):
        return {"FP": self.false_positive, "FN": self.false_negative, "TP": self.true_positive, "TN": self.true_negative}

    def format_money(self, value):
        symbols = {"GBP": "£", "USD": "$", "EUR": "€", "INR": "₹"}
        symbol = symbols.get(self.currency.upper(), f"{self.currency} ")
        return f"{symbol}{value:,.2f}"
