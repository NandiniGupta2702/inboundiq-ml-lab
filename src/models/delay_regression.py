"""Compare PO-line delay-days regressors at order creation."""

from src.models.po_training import main


if __name__ == "__main__":
    main("delay_regressor")
