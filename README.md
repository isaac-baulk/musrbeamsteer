# MuSR Beam Steering

![MuSR beam steering](https://raw.githubusercontent.com/isaac-baulk/musrbeamsteer/main/resources/GM-steer.png)

Program to automatically steer beam onto sample in MuSR. This code has capabilities to be generalised to a wide range of settings where various PVs must be scanned over and a certain metric should be minimised.

This project relies on the <https://github.com/TymoteuszTula/PCA_Exp> repo. DOI: <https://doi.org/10.5281/zenodo.4495484>
Relevant files are found in `musrbeamsteer/utils/TT_PCA`.

Credit to Alex Louat for developing ```gp_kg_minimizer.py```.

## Installing dependencies

The two implementations have separate optional dependency sets. Install only
the set for the implementation you intend to use:

```shell
python -m pip install ".[bluesky-v1]"
```

or:

```shell
python -m pip install ".[genie-mantid]"
```

The Genie/Mantid extra installs `genie_python` and the Python libraries, but
Mantid itself must be installed separately in a compatible conda/mamba
environment. To run the Bluesky tests, install:

```shell
python -m pip install ".[bluesky-v1,test]"
```

## genie-mantid

Uses Mantid for data reduction and processing from NeXus files, a choice of 'metric functions' to quantify goodness of steering,
and a Generic Gaussian-Process + approximate Knowledge-Gradient Bayesian optimisation process to choose the next set of currents for steering magnets.
Uses standard genie python commands for beginning and ending DAE runs.

Mantid must be installed in a mamba env (see <https://www.mantidproject.org/installation/index>) alongside the dependencies installed by the `genie-mantid` extra.

Other dependencies:
- numpy
- matplotlib
- scipy
- scikit-learn

Edit user configuration variables in `musrbeamsteer/genie_mantid/optimised_integrated_gp.py`. To run the Genie/Mantid optimiser from the repository root, execute:

```shell
python -m musrbeamsteer.genie_mantid.optimised_integrated_gp
```

## bluesky-v1

Bluesky-v1 instead uses the bluesky library for all data acquisition, processing, and interaction with DAE and steering blocks via EPICS. Can be run in entirely synthetic mode, which does not require live IBEX servers and generates purely synthetic asymmetry data. For connection tests, can be run with live motors but synthetic data. Note - bluesky-v1 interfaces with existing DAE/DAE 2 systems which interface with bluesky. This is the standard data acquisition electronics system for MuSR, HIFI, EMU, ARGUS.

The `bluesky-v1` extra includes Bluesky, Ophyd Async, `ibex_bluesky_core`
(<https://github.com/ISISComputingGroup/ibex_bluesky_core>), and the numerical,
plotting, and GUI dependencies.

Edit user configuration in `musrbeamsteer/bluesky_v1/blueskysteercore/musr_steering_main.py`.
From the repository root, run the configured Bluesky plan with:

```shell
python -m musrbeamsteer.bluesky_v1.examples.windows_test
```

To launch the GUI, run:

```shell
python -m musrbeamsteer.bluesky_v1.gui.gui_main
```

## bluesky-kafka

Bluesky-kafka will use the new DAQ event-streaming data acquisition system used on SuperMuSR to read current frame data.

## Docs

Docs are a bit of a WIP but can be found at <https://isaac-baulk.github.io/musrbeamsteer/>.

## License

This project is licensed under the GNU General Public License v3.0 (GPLv3) - see the [LICENSE](https://github.com/isaac-baulk/musrbeamsteer/blob/main/LICENSE) file for details.
