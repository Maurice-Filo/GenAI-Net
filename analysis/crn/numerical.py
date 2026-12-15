"""Figures 3, 15 and 22. Plot RPA search trajectories and discovery routes."""
import json
from plot_ga_adagrad import analyze, OUT
from results_figures import numerical, rpa_provenance, style

if __name__ == '__main__':
    analyze(json.loads((OUT / 'frozen_runs.json').read_text()))
    style()
    numerical(None)
    numerical(None, full=True)
    rpa_provenance()
