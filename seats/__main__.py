"""python -m seats [tune|test|figures|all]"""
import argparse

from . import experiments, figures

parser = argparse.ArgumentParser(prog="python -m seats", description=__doc__)
parser.add_argument("stage", nargs="?", default="all", choices=("tune", "test", "figures", "all"),
                    help="tune — train/validation; test — итоговая оценка; figures — графики и таблицы")
stage = parser.parse_args().stage

if stage in ("tune", "all"):
    experiments.tune()
if stage in ("test", "all"):
    experiments.evaluate()
if stage in ("figures", "all"):
    figures.build()
