from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    holdings_url: str
    basket_file: str
    tracking_file: str
    simulation_file: str
    etfs: list[str]
    watch_etfs: dict[str, str]  # 代號：類型
    top_n: int
    rebalance_band: float
    basket_max_age_days: int
    trade_fee: float
    trade_tax: float
    benchmarks: dict[str, str]
    index_ticker: str
    vix_ticker: str
    history_start: str
    tail_quantile: float
    min_history_weeks: int
    full_hedge_multiple: float
    contract_multiplier: float
    hedge_cost_bps: float
    hedge_carry_annual: float
    send_when: str

    def __post_init__(self):
        if both := set(self.etfs) & set(self.watch_etfs):
            raise ValueError(f"etfs 與 watch_etfs 重複：{'、'.join(sorted(both))}")
        if not 0 < self.tail_quantile < 0.5:
            raise ValueError("tail_quantile 必須介於 0 和 0.5 之間")
        if self.full_hedge_multiple <= 1:
            raise ValueError("full_hedge_multiple 必須大於 1")
        if self.send_when not in ("alert", "always"):
            raise ValueError("send_when 只能是 alert 或 always")


def load_config(path: str | Path = "config.yaml") -> Config:
    return Config(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
