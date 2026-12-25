"""Central configuration and domain constants for Singapore Pools TOTO (6/49)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "toto.db"
DEFAULT_BACKTEST_CACHE_PATH = DATA_DIR / "backtest_cache.json"

# Singapore Pools TOTO 6/49 rule constants
NUM_BALLS = 49
MAIN_PICK_COUNT = 6
ERA_649_START_DATE = "2014-10-07"  # Sales switched to 6/49 on 7 Oct 2014; first draw 9 Oct 2014
ORDINARY_TICKET_COST = 1.0  # SGD $1 per Ordinary Entry

# Official fixed payouts for Groups 5-7, and realistic median fallback payouts
# for variable pari-mutuel Groups 1-4 when historical share data is absent.
FIXED_PRIZES_SGD = {
    5: 50.0,
    6: 25.0,
    7: 10.0,
}

FALLBACK_VARIABLE_PRIZES_SGD = {
    1: 1_500_000.0,
    2: 120_000.0,
    3: 1_650.0,
    4: 330.0,
}

# Data sources
GITHUB_ARCHIVE_CSV_URL = (
    "https://raw.githubusercontent.com/playingmeow/SingaporePools/main/toto_prizes.csv"
)
SG_POOLS_DRAW_LIST_URL = (
    "https://www.singaporepools.com.sg/DataFileArchive/Lottery/Output/toto_result_draw_list_en.html"
)
SG_POOLS_DRAW_DETAIL_URL = (
    "https://www.singaporepools.com.sg/en/product/sr/Pages/toto_results.aspx"
)

# Default walk-forward backtest parameters
DEFAULT_EVAL_DRAWS = 250
DEFAULT_RETRAIN_STRIDE = 20
DEFAULT_SEEDS = (42, 137, 2025)
DEFAULT_TICKETS_PER_DRAW = 5
