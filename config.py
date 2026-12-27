"""All the settings you might want to change live here."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"

START_DATE = "2007-01-01"
MARKET_TICKER = "^NSEI"          # Nifty 50

DRAWDOWN_THRESHOLD = 0.20        # an episode starts at a 20% fall from the peak
SPLIT_DATE = "2019-01-01"        # train on episodes before this, test on those after
HORIZONS = {"6 months": 182, "1 year": 365, "2 years": 730}   # calendar days
RANDOM_SEED = 42

PRIVATE_BANKS = {
    "HDFCBANK.NS": "HDFC Bank", "ICICIBANK.NS": "ICICI Bank",
    "KOTAKBANK.NS": "Kotak Mahindra Bank", "AXISBANK.NS": "Axis Bank",
    "INDUSINDBK.NS": "IndusInd Bank", "YESBANK.NS": "Yes Bank",
    "FEDERALBNK.NS": "Federal Bank", "IDFCFIRSTB.NS": "IDFC First Bank",
    "BANDHANBNK.NS": "Bandhan Bank", "RBLBANK.NS": "RBL Bank",
    "AUBANK.NS": "AU Small Finance Bank", "CUB.NS": "City Union Bank",
    "KARURVYSYA.NS": "Karur Vysya Bank", "SOUTHBANK.NS": "South Indian Bank",
    "DCBBANK.NS": "DCB Bank", "KTKBANK.NS": "Karnataka Bank",
}
PSU_BANKS = {
    "SBIN.NS": "State Bank of India", "PNB.NS": "Punjab National Bank",
    "BANKBARODA.NS": "Bank of Baroda", "CANBK.NS": "Canara Bank",
    "UNIONBANK.NS": "Union Bank of India", "BANKINDIA.NS": "Bank of India",
    "INDIANB.NS": "Indian Bank", "CENTRALBK.NS": "Central Bank of India",
    "IOB.NS": "Indian Overseas Bank", "UCOBANK.NS": "UCO Bank",
    "MAHABANK.NS": "Bank of Maharashtra",
}
