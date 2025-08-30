# Off-chain RL starter (Gymnasium + Stable-Baselines3)

## Krav
- Python 3.10+
- macOS, Linux eller Windows

## Installation
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Kør træning
```bash
python train_ppo.py
```
Dette træner en PPO-policy mod et simpelt order-book miljø og gemmer modellen i `models/ppo_lob.zip`.

## Kør evaluering
```bash
python evaluate.py
```

## Koncepter (kort)
- **Observation**: Returns, L1–L5 dybde (sizes), egen position og kontanter.
- **Actions**: Hold, Market Buy/Sell, Limit Buy/Sell @ best.
- **Reward**: Ændring i equity (PnL) minus lille inventory-penalitet.
- **Friction**: Fees, slippage, latens, partial fills.

## Næste skridt
- Kalibrér simulatoren til et rigtigt marked (spreads/vol).
- Tilføj walk-the-book udførelse (L1–L5) og maker/taker-fees.
- Kør flere parallelle miljøer for hurtigere træning.
