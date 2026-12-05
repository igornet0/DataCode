# Examples: 10 — Charts

`plot` module. Folder: [`examples/en/10-plot/`](../../../examples/en/10-plot/)

| File | Topic |
|------|-------|
| `01-load-image.dc` … `05-full-example.dc` | images and windows |
| `06-subplots.dc` | plot grid |
| `07-bar-chart.dc` … `10-pie-chart.dc` | chart types |
| `11-save-chart.dc` | `plot.save()`: PNG without a window, headless |

Documentation: [2-language/modules/plot](../2-language/modules/plot/README.md)

```bash
datacode examples/en/10-plot/07-bar-chart.dc
```

Exporting charts without a graphical environment (Debian server, etc.):

```bash
env -u DISPLAY -u WAYLAND_DISPLAY datacode examples/en/10-plot/11-save-chart.dc
```
