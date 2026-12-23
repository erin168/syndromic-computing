"""Download the `cav` dataset from the R package msm and save it as data/cav.csv.

The dataset (heart-transplant recipients, Papworth Hospital; Sharples et al. 2003, Transplantation
76, 679-682) is distributed with msm (Jackson 2011, J. Stat. Softw. 38(8)), licensed GPL (>= 2).
A copy is already provided as data/cav.csv; run this script to rebuild it from the source.

Usage: python data/get_cav_data.py
"""
import io
import os
import urllib.request

import pyreadr

URL = "https://raw.githubusercontent.com/chjackson/msm/master/data/msmdata.rda"
here = os.path.dirname(os.path.abspath(__file__))
tmp = os.path.join(here, "msmdata.rda")
urllib.request.urlretrieve(URL, tmp)
cav = pyreadr.read_r(tmp)["cav"]
cav.to_csv(os.path.join(here, "cav.csv"), index=False)
os.remove(tmp)
print(f"cav: {cav.shape[0]} examinations, {cav.PTNUM.nunique()} patients -> data/cav.csv")
