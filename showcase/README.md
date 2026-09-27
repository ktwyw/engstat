# Showcase

- `app.py` - interactive toolkit (sample size, capability, control charts, Weibull, calibration,
  Monte Carlo uncertainty): `pip install -e ".[apps]"` then `streamlit run showcase/app.py`.
  To publish it free on Streamlit Community Cloud, point a new app at this repository with main file
  `showcase/app.py` (the root `requirements.txt` is used).
- `make_gallery.py` - regenerates the README figures and animations in `docs/images/`.
