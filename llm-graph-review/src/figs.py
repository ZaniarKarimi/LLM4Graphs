"""Plotting helpers (styles consistent)."""
import matplotlib.pyplot as plt

def simple_line(x, y, title, xlabel, ylabel, outpath):
    fig, ax = plt.subplots()
    ax.plot(x, y, marker='o')
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
