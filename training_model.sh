#!/bin/bash

source .venv/bin/activate
python train_dql.py --train --both --episodes 150 --iterations 8000 --chain_size 6 --epsilon_decay 2000 --quiet 2>&1 | tail -50
