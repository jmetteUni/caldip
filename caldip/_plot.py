"""
Universal plotting functions for caldip data visualization.

This module provides plotting functions that work with any instrument type.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional

# Import plotting libraries
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.colors as pc

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Import caldip functions
import caldip.core as cf
from caldip.config import parameters as params

def plot(
    instrument_data: Dict[str, Dict],
    reference_data: Dict[str, Dict],
    additional_variables: Optional[list] = None,
    config: Optional[Dict] = None,
    title: str = "Caldip Data Comparison",
    show_bottle_stops: bool = True,
    bottle_stop_params: Optional[Dict] = None,
) -> Optional[object]:
    """
    Create interactive caldip comparison plot for any instrument types.

    Subplot layout:
    - Row 1: Pressure
    - Row 2: Temperature
    - Row 3: Conductivity (if available)
    - Row 4: Oxygen (if available)
    - Row 5+: Additional variables requested via ``additional_variables``

    Parameters
    ----------
    instrument_data : dict
        Dictionary of instrument data by serial number:
        {
            serial: {
                'data': xr.Dataset,
                'config': dict,
                'type': str
            }
        }

    reference_data : dict
        Dictionary of reference (CTD) data by name:
        {
            name: {
                'data': xr.Dataset,
                'file': str
            }
        }

    additional_variables : list, optional
        List of variable names to plot additionally.

        The names must correspond to variable names in the xarray datasets.

        Example:
            additional_variables=["ph", "turbidity", "chlorophyll"]

        A separate subplot is created for every requested variable that
        exists in at least one instrument or reference dataset.

    config : dict, optional
        Configuration dictionary with deployment_time and recovery_time.

    title : str, optional
        Plot title.

    show_bottle_stops : bool, optional
        Whether to show bottle stop markers.

    bottle_stop_params : dict, optional
        Parameters for bottle stop detection.

    Returns
    -------
    plotly.graph_objects.Figure or None
        Interactive plot figure, or None if plotly is not available.
    """

    if not PLOTLY_AVAILABLE:
        print("Plotly not available - cannot create interactive plot")
        return None

    # ------------------------------------------------------------------
    # Default bottle stop parameters
    # ------------------------------------------------------------------
    if bottle_stop_params is None:
        bottle_stop_params = {
            "threshold_dbar_per_min": params.BOTTLE_STOP_THRESHOLD_DBAR_PER_MIN,
            "min_duration_seconds": params.BOTTLE_STOP_MIN_DURATION_SECONDS,
        }

    # ------------------------------------------------------------------
    # Normalize additional_variables
    # ------------------------------------------------------------------
    if additional_variables is None:
        additional_variables = []

    if isinstance(additional_variables, str):
        additional_variables = [additional_variables]

    # Remove duplicates while preserving order
    additional_variables = list(dict.fromkeys(additional_variables))

    # ------------------------------------------------------------------
    # Determine which standard variables are available
    # ------------------------------------------------------------------
    has_conductivity = False
    has_oxygen = False

    pressure_values = []
    temperature_values = []
    conductivity_values = []
    oxygen_values = {}

    # Values for additional variables
    additional_values = {
        variable: []
        for variable in additional_variables
    }

    # ------------------------------------------------------------------
    # Collect instrument data
    # ------------------------------------------------------------------
    for serial, info in instrument_data.items():
        ds = info["data"]

        if "pressure" in ds.data_vars:
            data = ds["pressure"].values
            pressure_values.extend(data[~np.isnan(data)])

        if "temperature" in ds.data_vars:
            data = ds["temperature"].values
            temperature_values.extend(data[~np.isnan(data)])

        if "conductivity" in ds.data_vars:
            data = ds["conductivity"].values
            data = data[~np.isnan(data)]

            if len(data) > 0:
                conductivity_values.extend(data)
                has_conductivity = True

        # Oxygen
        for oxy_var in ["oxygen", "oxygen_phase"]:
            if oxy_var in ds.data_vars:
                data = ds[oxy_var].values
                data = data[~np.isnan(data)]

                if len(data) > 0:
                    oxygen_values.setdefault(oxy_var, []).extend(data)
                    has_oxygen = True

                break

        # Additional variables
        for variable in additional_variables:
            if variable in ds.data_vars:
                data = ds[variable].values

                # Only numeric variables can sensibly be plotted
                if np.issubdtype(data.dtype, np.number):
                    data = data[~np.isnan(data)]

                    if len(data) > 0:
                        additional_values[variable].extend(data)

    # ------------------------------------------------------------------
    # Collect reference data
    # ------------------------------------------------------------------
    for name, info in reference_data.items():
        ds = info["data"]

        if "pressure" in ds.data_vars:
            data = ds["pressure"].values
            pressure_values.extend(data[~np.isnan(data)])

        # CTD temperatures
        for tvar in ["temperature", "temperature_2"]:
            if tvar in ds.data_vars:
                data = ds[tvar].values
                temperature_values.extend(data[~np.isnan(data)])

        # CTD conductivity
        if has_conductivity:
            for cvar in ["conductivity", "conductivity_2"]:
                if cvar in ds.data_vars:
                    data = ds[cvar].values
                    data = data[~np.isnan(data)]

                    if len(data) > 0:
                        conductivity_values.extend(data)

        # CTD oxygen
        if has_oxygen and "oxygen" in ds.data_vars:
            data = ds["oxygen"].values
            data = data[~np.isnan(data)]

            if len(data) > 0:
                oxygen_values.setdefault("oxygen", []).extend(data)

        # Additional variables
        for variable in additional_variables:
            if variable in ds.data_vars:
                data = ds[variable].values

                if np.issubdtype(data.dtype, np.number):
                    data = data[~np.isnan(data)]

                    if len(data) > 0:
                        additional_values[variable].extend(data)

    # ------------------------------------------------------------------
    # Only plot requested additional variables that actually exist
    # ------------------------------------------------------------------
    active_additional_variables = [
        variable
        for variable in additional_variables
        if len(additional_values[variable]) > 0
    ]

    # Warn about requested variables that were not found
    missing_variables = [
        variable
        for variable in additional_variables
        if variable not in active_additional_variables
    ]

    if missing_variables:
        print(
            "Warning: requested additional variables were not found "
            f"with numeric data: {missing_variables}"
        )

    # ------------------------------------------------------------------
    # Axis ranges
    # ------------------------------------------------------------------
    def smart_range(values, padding=0.05):
        """
        Return [min, max] axis range with fractional padding.
        Defaults to [0, 1] for empty input.
        """
        if not values:
            return [0, 1]

        min_val = min(values)
        max_val = max(values)

        range_val = max_val - min_val

        # Handle constant data
        if range_val == 0:
            pad = abs(min_val) * padding

            if pad == 0:
                pad = 1

            return [min_val - pad, max_val + pad]

        pad = range_val * padding

        return [min_val - pad, max_val + pad]

    pressure_range = smart_range(pressure_values)
    temperature_range = smart_range(temperature_values)
    conductivity_range = smart_range(conductivity_values)

    oxygen_range = smart_range(
        [
            value
            for values in oxygen_values.values()
            for value in values
        ]
    )

    additional_ranges = {
        variable: smart_range(additional_values[variable])
        for variable in active_additional_variables
    }

    # ------------------------------------------------------------------
    # Determine subplot rows dynamically
    # ------------------------------------------------------------------
    PRESSURE_ROW = 1
    TEMPERATURE_ROW = 2

    next_row = 3

    if has_conductivity:
        CONDUCTIVITY_ROW = next_row
        next_row += 1
    else:
        CONDUCTIVITY_ROW = None

    if has_oxygen:
        OXYGEN_ROW = next_row
        next_row += 1
    else:
        OXYGEN_ROW = None

    # Additional variables get the remaining rows
    additional_rows = {}

    for variable in active_additional_variables:
        additional_rows[variable] = next_row
        next_row += 1

    n_rows = next_row - 1

    # ------------------------------------------------------------------
    # Create subplot titles
    # ------------------------------------------------------------------
    ctd_name = list(reference_data.keys())[0] if reference_data else "CTD"

    subplot_titles = [
        f"{title} / CTD {ctd_name}",
        "",
    ]

    if has_conductivity:
        subplot_titles.append("")

    if has_oxygen:
        subplot_titles.append("")

    # Additional variables don't need their own title because the
    # y-axis will contain the variable name.
    for _ in active_additional_variables:
        subplot_titles.append("")

    # Equal row heights
    row_heights = [1 / n_rows] * n_rows

    # ------------------------------------------------------------------
    # Create figure
    # ------------------------------------------------------------------
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        subplot_titles=subplot_titles,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=row_heights,
    )

    # ------------------------------------------------------------------
    # Generate instrument colors
    # ------------------------------------------------------------------
    instrument_serials = list(instrument_data.keys())

    base_colors = (
        pc.qualitative.Plotly
        + pc.qualitative.D3
        + pc.qualitative.G10
    )

    color_map = {
        serial: base_colors[i % len(base_colors)]
        for i, serial in enumerate(instrument_serials)
    }

    # ------------------------------------------------------------------
    # Plot instrument data
    # ------------------------------------------------------------------
    for serial, info in instrument_data.items():

        ds = info["data"]
        color = color_map[serial]

        instrument_label = info["config"].get(
            "label",
            "Unknown"
        )

        instrument_type = info["config"].get(
            "instrument",
            ""
        ).lower()

        # Determine legend name and line style
        if instrument_type == "sbe" or "sbe" in instrument_label.lower():
            legend_name = f"MC {serial}"
            line_dash = "solid"

        elif instrument_type == "rbr":

            if "solo" in instrument_label.lower():
                legend_name = f"solo {serial}"

            elif "tr" in instrument_label.lower():
                legend_name = f"TR {serial}"

            else:
                legend_name = f"RBR {serial}"

            line_dash = "dash"

        else:
            legend_name = f"{serial}"
            line_dash = "solid"

        line_style = dict(
            color=color,
            width=2,
            dash=line_dash,
        )

        show_legend = True

        # --------------------------------------------------------------
        # Pressure
        # --------------------------------------------------------------
        if "pressure" in ds.data_vars:

            fig.add_trace(
                go.Scatter(
                    x=ds.time.values,
                    y=ds["pressure"].values,
                    mode="lines",
                    name=legend_name,
                    line=line_style,
                    hoverinfo="skip",
                    legendgroup=serial,
                    showlegend=show_legend,
                ),
                row=PRESSURE_ROW,
                col=1,
            )

            show_legend = False

        # --------------------------------------------------------------
        # Temperature
        # --------------------------------------------------------------
        if "temperature" in ds.data_vars:

            fig.add_trace(
                go.Scatter(
                    x=ds.time.values,
                    y=ds["temperature"].values,
                    mode="lines",
                    name=legend_name,
                    line=line_style,
                    hoverinfo="skip",
                    legendgroup=serial,
                    showlegend=show_legend,
                ),
                row=TEMPERATURE_ROW,
                col=1,
            )

            show_legend = False

        # --------------------------------------------------------------
        # Conductivity
        # --------------------------------------------------------------
        if (
            CONDUCTIVITY_ROW is not None
            and "conductivity" in ds.data_vars
        ):

            fig.add_trace(
                go.Scatter(
                    x=ds.time.values,
                    y=ds["conductivity"].values,
                    mode="lines",
                    name=legend_name,
                    line=line_style,
                    hoverinfo="skip",
                    legendgroup=serial,
                    showlegend=False,
                ),
                row=CONDUCTIVITY_ROW,
                col=1,
            )

        # --------------------------------------------------------------
        # Oxygen
        # --------------------------------------------------------------
        if OXYGEN_ROW is not None:

            for oxy_var in ["oxygen", "oxygen_phase"]:

                if oxy_var in ds.data_vars:

                    fig.add_trace(
                        go.Scatter(
                            x=ds.time.values,
                            y=ds[oxy_var].values,
                            mode="lines",
                            name=legend_name,
                            line=line_style,
                            hoverinfo="skip",
                            legendgroup=serial,
                            showlegend=False,
                        ),
                        row=OXYGEN_ROW,
                        col=1,
                    )

                    break

        # --------------------------------------------------------------
        # Additional variables
        # --------------------------------------------------------------
        for variable, row in additional_rows.items():

            if variable not in ds.data_vars:
                continue

            data = ds[variable].values

            # Skip non-numeric variables
            if not np.issubdtype(data.dtype, np.number):
                continue

            fig.add_trace(
                go.Scatter(
                    x=ds.time.values,
                    y=data,
                    mode="lines",
                    name=legend_name,
                    line=line_style,
                    hoverinfo="skip",
                    legendgroup=serial,
                    showlegend=False,
                ),
                row=row,
                col=1,
            )

    # ------------------------------------------------------------------
    # Plot reference data
    # ------------------------------------------------------------------
    ref_colors = [
        "black",
        "gray",
        "darkred",
        "darkblue",
    ]

    for i, (name, info) in enumerate(reference_data.items()):

        ds = info["data"]

        ref_color = ref_colors[i % len(ref_colors)]

        # --------------------------------------------------------------
        # Pressure
        # --------------------------------------------------------------
        if "pressure" in ds.data_vars:

            fig.add_trace(
                go.Scatter(
                    x=ds.time.values,
                    y=ds["pressure"].values,
                    mode="lines",
                    name=f"CTD {name}",
                    line=dict(
                        color=ref_color,
                        width=3,
                    ),
                    hoverinfo="skip",
                    legendgroup=f"ctd_{name}",
                    showlegend=False,
                ),
                row=PRESSURE_ROW,
                col=1,
            )

        # --------------------------------------------------------------
        # Temperature
        # --------------------------------------------------------------
        for tvar, tlabel, tcolor, twidth in [
            ("temperature", "CTD T1", "black", 3),
            ("temperature_2", "CTD T2", "gray", 2),
        ]:

            if tvar in ds.data_vars:

                fig.add_trace(
                    go.Scatter(
                        x=ds.time.values,
                        y=ds[tvar].values,
                        mode="lines",
                        name=tlabel,
                        line=dict(
                            color=tcolor,
                            width=twidth,
                        ),
                        hoverinfo="skip",
                        legendgroup=f"ctd_{tvar}",
                        showlegend=True,
                    ),
                    row=TEMPERATURE_ROW,
                    col=1,
                )

        # --------------------------------------------------------------
        # Conductivity
        # --------------------------------------------------------------
        if CONDUCTIVITY_ROW is not None:

            for cvar, clabel, ccolor, cwidth in [
                ("conductivity", "CTD C1", "black", 3),
                ("conductivity_2", "CTD C2", "gray", 2),
            ]:

                if cvar in ds.data_vars:

                    fig.add_trace(
                        go.Scatter(
                            x=ds.time.values,
                            y=ds[cvar].values,
                            mode="lines",
                            name=clabel,
                            line=dict(
                                color=ccolor,
                                width=cwidth,
                            ),
                            hoverinfo="skip",
                            legendgroup=f"ctd_{cvar}",
                            showlegend=True,
                        ),
                        row=CONDUCTIVITY_ROW,
                        col=1,
                    )

        # --------------------------------------------------------------
        # Oxygen
        # --------------------------------------------------------------
        if (
            OXYGEN_ROW is not None
            and "oxygen" in ds.data_vars
        ):

            fig.add_trace(
                go.Scatter(
                    x=ds.time.values,
                    y=ds["oxygen"].values,
                    mode="lines",
                    name="CTD O2",
                    line=dict(
                        color="black",
                        width=3,
                    ),
                    hoverinfo="skip",
                    legendgroup="ctd_o",
                    showlegend=False,
                ),
                row=OXYGEN_ROW,
                col=1,
            )

        # --------------------------------------------------------------
        # Additional variables
        # --------------------------------------------------------------
        for variable, row in additional_rows.items():

            if variable not in ds.data_vars:
                continue

            data = ds[variable].values

            if not np.issubdtype(data.dtype, np.number):
                continue

            fig.add_trace(
                go.Scatter(
                    x=ds.time.values,
                    y=data,
                    mode="lines",
                    name=f"CTD {variable}",
                    line=dict(
                        color="black",
                        width=3,
                    ),
                    hoverinfo="skip",
                    legendgroup=f"ctd_{variable}",
                    showlegend=True,
                ),
                row=row,
                col=1,
            )

    # ------------------------------------------------------------------
    # Y-axis labels and ranges
    # ------------------------------------------------------------------
    fig.update_yaxes(
        range=pressure_range,
        title_text="Pressure (dbar)",
        row=PRESSURE_ROW,
        col=1,
    )

    fig.update_yaxes(
        range=temperature_range,
        title_text="Temperature (°C)",
        row=TEMPERATURE_ROW,
        col=1,
    )

    if CONDUCTIVITY_ROW is not None:

        fig.update_yaxes(
            range=conductivity_range,
            title_text="Conductivity (mS/cm)",
            row=CONDUCTIVITY_ROW,
            col=1,
        )

    if OXYGEN_ROW is not None:

        fig.update_yaxes(
            range=oxygen_range,
            title_text="Oxygen (μmol/L | phase°)",
            row=OXYGEN_ROW,
            col=1,
        )

    # Additional variables
    for variable, row in additional_rows.items():

        fig.update_yaxes(
            range=additional_ranges[variable],
            title_text=variable,
            row=row,
            col=1,
        )

    # ------------------------------------------------------------------
    # X-axis
    # ------------------------------------------------------------------
    for row in range(1, n_rows + 1):

        fig.update_xaxes(
            title_text="",
            showticklabels=True,
            row=row,
            col=1,
        )

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    fig.update_layout(
        height=300 * n_rows + 100,
        hovermode=False,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
        ),
    )

    # Gridlines
    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor="rgba(128,128,128,0.2)",
    )

    fig.update_yaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor="rgba(128,128,128,0.2)",
    )

    # ------------------------------------------------------------------
    # Deployment / recovery limits
    # ------------------------------------------------------------------
    if (
        config
        and "deployment_time" in config
        and "recovery_time" in config
    ):

        deployment_time = pd.to_datetime(
            config["deployment_time"]
        )

        recovery_time = pd.to_datetime(
            config["recovery_time"]
        )

        fig.update_xaxes(
            range=[
                deployment_time,
                recovery_time,
            ]
        )

    # ------------------------------------------------------------------
    # Bottle stop markers
    # ------------------------------------------------------------------
    if show_bottle_stops and reference_data:

        ref_name = list(reference_data.keys())[0]

        ref_ds = reference_data[ref_name]["data"]

        bottle_stops = cf.find_bottle_stops(
            ref_ds,
            threshold_dbar_per_min=bottle_stop_params[
                "threshold_dbar_per_min"
            ],
            min_duration_seconds=bottle_stop_params[
                "min_duration_seconds"
            ],
        )

        if bottle_stops:

            print(
                f"\nFound {len(bottle_stops)} bottle stops:"
            )

            for i, stop in enumerate(bottle_stops, 1):

                print(
                    f"  Stop {i}: "
                    f"{stop['start_time']} to "
                    f"{stop['end_time']} "
                    f"({stop['duration_seconds']:.0f}s) "
                    f"at {stop['pressure']:.1f} dbar"
                )

                # Comparison period
                end_dt = pd.to_datetime(
                    stop["end_time"]
                )

                comp_end = (
                    end_dt
                    - pd.Timedelta(seconds=30)
                )

                comp_start = (
                    comp_end
                    - pd.Timedelta(minutes=2)
                )

                # Add markers to every subplot
                for row in range(1, n_rows + 1):

                    if row == PRESSURE_ROW:
                        y_range = pressure_range

                    elif row == TEMPERATURE_ROW:
                        y_range = temperature_range

                    elif (
                        CONDUCTIVITY_ROW is not None
                        and row == CONDUCTIVITY_ROW
                    ):
                        y_range = conductivity_range

                    elif (
                        OXYGEN_ROW is not None
                        and row == OXYGEN_ROW
                    ):
                        y_range = oxygen_range

                    elif row in additional_rows.values():

                        variable = next(
                            variable
                            for variable, variable_row
                            in additional_rows.items()
                            if variable_row == row
                        )

                        y_range = additional_ranges[
                            variable
                        ]

                    else:
                        y_range = temperature_range

                    # Start of bottle stop
                    fig.add_trace(
                        go.Scatter(
                            x=[
                                stop["start_time"],
                                stop["start_time"],
                            ],
                            y=y_range,
                            mode="lines",
                            line=dict(
                                color="blue",
                                width=2,
                            ),
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=row,
                        col=1,
                    )

                    # End of bottle stop
                    fig.add_trace(
                        go.Scatter(
                            x=[
                                stop["end_time"],
                                stop["end_time"],
                            ],
                            y=y_range,
                            mode="lines",
                            line=dict(
                                color="red",
                                width=2,
                            ),
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=row,
                        col=1,
                    )

                    # Comparison period start
                    fig.add_trace(
                        go.Scatter(
                            x=[
                                comp_start,
                                comp_start,
                            ],
                            y=y_range,
                            mode="lines",
                            line=dict(
                                color="black",
                                width=1,
                                dash="dot",
                            ),
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=row,
                        col=1,
                    )

                    # Comparison period end
                    fig.add_trace(
                        go.Scatter(
                            x=[
                                comp_end,
                                comp_end,
                            ],
                            y=y_range,
                            mode="lines",
                            line=dict(
                                color="black",
                                width=1,
                                dash="dot",
                            ),
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=row,
                        col=1,
                    )

    return fig