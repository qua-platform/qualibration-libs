from typing import Tuple, Union

from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from qm import Program, QuantumMachinesManager, SimulationConfig, FullQuaConfig
from qm.simulate import SimulatorSamples
from qm.waveform_report import WaveformReport

from qualibration_libs.parameters.common import CommonNodeParameters

__all__ = ["simulate_and_plot"]


def simulate_and_plot(
    qmm: QuantumMachinesManager,
    config: FullQuaConfig,
    program: Program,
    node_parameters: CommonNodeParameters,
) -> Tuple[SimulatorSamples, Figure, Union[WaveformReport, None]]:
    """
    Simulates a QUA program and plots the simulated samples.
    Also generates the corresponding waveform report if applicable.

    Parameters:
    qmm (QuantumMachinesManager): The Quantum Machines Manager instance.
    config (dict): The configuration dictionary for the OPX.
    program (Program): The QUA program to be simulated.
    node_parameters (CommonNodeParameters): Common parameters for the node, including `simulation_duration_ns` and
        `use_waveform_report`.

    Returns:
    Tuple[SimulatorSamples, Figure, Dict]: A tuple containing the simulated samples, the figure of the plotted samples,
        and the waveform report if applicable.
    """

    # Simulates the QUA program for the specified duration
    simulation_config = SimulationConfig(duration=node_parameters.simulation_duration_ns // 4)

    # Simulate no longer blocks python until the simulation is done
    job = qmm.simulate(config, program, simulation_config)

    if hasattr(job, "wait_until"):
        # OPX1000 / QOP 3.x
        job.wait_until("Done")

    # Plot the simulated samples
    samples = job.get_simulated_samples()
    fig, ax = plt.subplots(nrows=len(samples.keys()), sharex=True)

    for i, con in enumerate(samples.keys()):
        plt.subplot(len(samples.keys()), 1, i + 1)
        samples[con].plot()
        plt.title(con)
    plt.tight_layout()

    if node_parameters.use_waveform_report:
        wf_report = job.get_simulated_waveform_report()
        wf_report.create_plot(samples, plot=True, save_path=None)
        return samples, fig, wf_report

    return samples, fig, None
