"""Compare shipment transit-day regressors at ASN visibility."""

from src.models.po_training import main


if __name__ == "__main__":
    main("eta_regressor")
