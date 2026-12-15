# IssyOsborne

Cette version sépare le moteur numérique, le profil initial, les tracés, les imports/exports et l'interface graphique.

## Lancement GUI

```bash
python main.py
```

## Architecture

```text
main.py
issy_osborne/
  core/
    params.py
    results.py
    profile_builder.py
    transient_model.py
    starvation.py
    engine.py
  gui/
    app.py
  plotting/
    plot_manager.py
  io/
    csv_io.py
  utils/
    interpolation.py
    math_utils.py
tests/
```

## Rôle des classes principales

- `Params`: paramètres de calcul.
- `InitialProfileBuilder`: génération de h(x,0).
- `TransientEHLModel`: calcul h(x,t).
- `StarvationModel`: coefficient de starvation.
- `IssyOsborneEngine`: orchestration profil + transitoire.
- `PlotManager`: tracés Matplotlib.
- `IssyOsborneApp`: interface Tkinter.
