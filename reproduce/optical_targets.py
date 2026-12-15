"""Check the three attainable optical spectra against their ordered reference stacks."""
import argparse
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prepared',type=Path,help='Directory prepared with optics.py --variant main')
    args = parser.parse_args()
    prepared = args.prepared.resolve()
    sys.path.insert(0,str(prepared/'source'))
    from Opto.simulator import Simulator
    from Opto.optogpt_baseline import OptoGPT
    simulator = Simulator()
    release = Path(__file__).resolve().parents[1]
    data = release / 'data'
    archive = json.loads((data / 'manifest.json').read_text())['archive']
    with tarfile.open(data / archive) as package:
        for target in ('dielectric_6','dielectric_12','metal_dielectric_8'):
            ref = json.load(package.extractfile(f'optics/targets/{target}.json'))
            values = simulator.evaluate(ref['materials'],ref['thickness_nm']).vector().detach().numpy().ravel()
            recorded = np.load(prepared/'targets'/target/'target.npy').ravel()
            np.testing.assert_allclose(values,recorded,rtol=0,atol=1e-10)
            csv = np.genfromtxt(io.BytesIO(package.extractfile(f'optics/targets/{target}.csv').read()),delimiter=',',skip_header=1)
            np.testing.assert_allclose(recorded,np.r_[csv[:,1],csv[:,2]],rtol=0,atol=1e-10)
            print(target, 'max absolute difference', np.max(np.abs(values-recorded)))
    model = OptoGPT(prepared/'checkpoint')
    n_params = sum(p.numel() for p in model.model.parameters())
    print('Loaded OptoGPT checkpoint, parameters',n_params)


if __name__ == '__main__':
    main()
