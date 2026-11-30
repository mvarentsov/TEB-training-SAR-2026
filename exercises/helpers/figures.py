"""Display Plotly figures in Jupyter, VS Code and Colab."""

import numpy as np
import pandas as pd


def show_figure(fig, *, colab, x_label, time_step=None):
    """Show a figure with numeric ordinates and a label on its bottom x axis.

    If `time_step` is given, the x axes represent dates. Regular time series
    store their first ISO timestamp and spacing in milliseconds. Plot values
    are rounded to four decimals to keep notebook outputs compact.
    """
    step = pd.Timedelta(time_step) if time_step is not None else None
    for trace in fig.data:
        if trace.y is not None:
            trace.y = np.asarray(trace.y, dtype=float).round(4).tolist()
        if trace.x is None or not len(trace.x):
            continue
        if step is None:
            values = np.asarray(trace.x)
            if np.issubdtype(values.dtype, np.number):
                trace.x = values.tolist()
            continue
        times = pd.DatetimeIndex(trace.x)
        if (times[1:] - times[:-1] == step).all():
            trace.update(x0=times[0].isoformat(), dx=step / pd.Timedelta(milliseconds=1), x=None)
        else:
            trace.x = [time.isoformat() for time in times]
    if step is not None:
        fig.update_xaxes(type="date")
    fig.update_xaxes(title_text=x_label, selector={"matches": None})
    fig.show(renderer="colab" if colab is not None else "plotly_mimetype")
