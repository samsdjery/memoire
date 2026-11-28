# -*- coding: utf-8 -*-
"""
Created on Tue Sep 30 10:53:57 2026

@author: admin123
"""

#%% INSTALLATION PACKAGES
# pip install --upgrade statsmodels
# pip install xlrd
# pip install scipy==1.11.4
# pip install statsmodels==0.14.4 scipy==1.13.1
# pip install linearmodels 
# pip install cdsapi xarray netCDF4
# pip install netcdf4


import os
import math
import statistics
import matplotlib
matplotlib.use('TkAgg')  # ou 'Qt5Agg'
import matplotlib.pyplot as plt
import pandas as pd
import glob
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import statsmodels.api as sm
from sklearn.model_selection import KFold
from stargazer.stargazer import Stargazer, LineLocation
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.datasets import make_regression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.svm import SVR
from linearmodels.iv import IV2SLS   # modèle IV diagnostique (observabilité), rétabli en V45
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_score
from linearmodels.panel import PanelOLS
from linearmodels import RandomEffects
from matplotlib.ticker import FuncFormatter
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker


def _couleur_texte(rgba):
    """Couleur du texte posé sur une case colorée : blanc ou noir selon la luminance relative
    du fond (WCAG 2.x), pour un contraste d'au moins 4,5:1."""
    _lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    _lum = 0.2126 * _lin[0] + 0.7152 * _lin[1] + 0.0722 * _lin[2]
    return "white" if _lum < 0.179 else "black"


def _fr(v, d=0):
    """Nombre au format français pour les figures : virgule décimale, espace fine insécable (U+202F)
    entre les milliers, comme dans les tableaux, et vrai signe moins (U+2212). Ex. : 1 683,4 ; −0,25."""
    return f"{v:,.{d}f}".replace(",", "\u202f").replace(".", ",").replace("-", "\u2212")


class _ScalarFr(mticker.ScalarFormatter):
    """Graduations par défaut (axes linéaires, barres de couleur) au format français : virgule décimale
    et espace fine insécable entre les milliers, sauf sur un axe d'années (2005, 2010... d'un seul bloc)."""
    def __call__(self, x, pos=None):
        s = super().__call__(x, pos)
        if s.startswith("$"):                      # texte mathématique : virgule sans espace après
            return s.replace(".", "{,}")
        ent, _, dec = s.partition(".")
        chif = ent.lstrip("\u2212-")
        annees = len(self.locs) > 0 and all(1900 <= v <= 2100 for v in self.locs)
        if not annees and chif.isdigit() and len(chif) > 3:
            ent = ent[:len(ent) - len(chif)] + f"{int(chif):,}".replace(",", "\u202f")
        return ent + ("," + dec if dec else "")

    def get_offset(self):
        s = super().get_offset()
        return s.replace(".", "{,}") if s.startswith("$") else s.replace(".", ",")


class _PourcentFr(mticker.PercentFormatter):
    """PercentFormatter au format français : virgule décimale et espace avant le symbole (12,5 %)."""
    def __init__(self, xmax=100, decimals=None):
        super().__init__(xmax=xmax, decimals=decimals, symbol=" %")

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


# Formateur par défaut de matplotlib remplacé par _ScalarFr : les graduations sans formateur explicite
# (axes linéaires, barres de couleur) passent aussi au format français.
import matplotlib.scale as _mscale
_mscale.ScalarFormatter = _ScalarFr
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
from statsmodels.tsa.stattools    import adfuller, kpss, coint
from statsmodels.stats.diagnostic import (
    het_breuschpagan, het_white, acorr_breusch_godfrey, linear_reset)
from statsmodels.stats.stattools  import durbin_watson, jarque_bera

#%% CHEMIN DE TRAVAIL
# #############################################################################
# Définition des chemins
# ###################################################################################

baseDir = r"C:\Users\admin123\Desktop\Maitrise"

#fig_dir = os.path.join(baseDir, "Figure")
#tab_dir = os.path.join(baseDir, "Tableau")


fig_dir = os.path.join(baseDir, "Figure\PUR")
tab_dir = os.path.join(baseDir, "Tableau\PUR")
os.makedirs(fig_dir, exist_ok=True)
os.makedirs(tab_dir, exist_ok=True)
#%% CHARGEMENT DES DONNEES
# ##################################################################################
# Chargement des donnéeS
# #####################################################################################

VIIRS_CANADA_REGION = pd.read_csv(
    os.path.join(baseDir, "arcgis", "resultat", "viirs_zonal_2012_2024.csv")
)

VIIRS_CANADA_REGION_RESAMPL = pd.read_csv(
    os.path.join(baseDir, "arcgis", "resultat", "viirs_zonal_2012_2024_moll_resampl.csv")
)

VIIRS_CANADA_REGION_Filt_03 = pd.read_csv(
    os.path.join(baseDir, "arcgis", "resultat", "viirs_zonal_2012_2024_Filt_03.csv")
)

VIIRS_NUNAVUT_MINE_VILLE = pd.read_csv(
    os.path.join(baseDir, "arcgis", "resultat", "viirs_zonal_mine_2012_2024.csv")
)

#VIIRS_NUNAVUT_MINE_VILLE_RESAMPL = pd.read_csv(
#    os.path.join(baseDir, "arcgis", "resultat", "viirs_zonal_mine_2012_2024_moll_resampl.csv")
#)

VIIRS_NUNAVUT_MINE_VILLE_RESAMPL = pd.read_csv(
    os.path.join(baseDir, "arcgis", "resultat", "viirs_zonal_mine_2012_2024_moll_resampl_pur.csv")
)


#------------------- CHANGEMENT DE NOM SUM A VIIRS SUM
VIIRS_CANADA_REGION = VIIRS_CANADA_REGION.rename(columns={"SUM": "VIIRS_SUM"})

VIIRS_CANADA_REGION_Filt_03 = VIIRS_CANADA_REGION_Filt_03.rename(
    columns={"SUM": "VIIRS_SUM_F"})

VIIRS_CANADA_REGION_RESAMPL = VIIRS_CANADA_REGION_RESAMPL.rename(
    columns={"SUM": "VIIRS_SUM_RESAMPL"})

VIIRS_NUNAVUT_MINE_VILLE = VIIRS_NUNAVUT_MINE_VILLE.rename(
    columns={"SUM": "VIIRS_SUM_RESAMPL"})

VIIRS_NUNAVUT_MINE_VILLE_RESAMPL = VIIRS_NUNAVUT_MINE_VILLE_RESAMPL.rename(
    columns={"SUM": "VIIRS_SUM_RESAMPL"})



##################### Chargement des données DMSP

DMSP_CANADA_REGION = pd.read_csv(
    os.path.join(baseDir, "arcgis", "resultat", "dmsp_zonal_2000_2013_moll.csv")
)

#DMSP_NUNAVUT_MINE_VILLE = pd.read_csv(
#    os.path.join(baseDir, "arcgis", "resultat", "dmsp_zonal_mine_2000_2013_moll.csv")
#)

DMSP_NUNAVUT_MINE_VILLE = pd.read_csv(
    os.path.join(baseDir, "arcgis", "resultat", "dmsp_zonal_mine_2000_2013_moll_pur.csv")
)

#------------- CHANGEMENT DE NOM SUM A DMSP_SUM
DMSP_CANADA_REGION = DMSP_CANADA_REGION.rename(columns={"SUM": "DMSP_SUM"})

DMSP_NUNAVUT_MINE_VILLE = DMSP_NUNAVUT_MINE_VILLE.rename(
    columns={"SUM": "DMSP_SUM"}
)

####################### Chargement des données économiques

POPULATION = pd.read_excel(
    os.path.join(baseDir, "donnees_ent_stat", "DONNEES_POPULATION.xlsx")
)

EMPLOI_MINE = pd.read_excel(
    os.path.join(baseDir, "donnees_ent_stat", "EMPLOI_MINE.xlsx")
)

DONNEES_NUNAVUT = pd.read_excel(
    os.path.join(baseDir, "donnees_ent_stat", "DONNEES_NUNAVUT.xlsx")
)

DONNEES_CANADA = pd.read_excel(
    os.path.join(baseDir, "donnees_ent_stat", "PIB_CANADA.xlsx")
)


INF_REGION_CANADA = pd.read_excel(
    os.path.join(baseDir, "arcgis", "resultat", "DONNEES_REGION_CANADA.xls")
)

INF_MINE_CANADA = pd.read_excel(
    os.path.join(baseDir, "arcgis", "resultat", "MINES_INFORMATIONS.xls")
)

cover_total = pd.read_csv(
    os.path.join(baseDir, "donnees_meteo", "cloud_cover_nunavut_annuel.csv")
)

# Fichier météo annuel instrument_composite (cloud_cover + part_clair
# + h_nuit_astro + part_nuit + h_obs + observabilite). Deux colonnes sont
# utilisées : la vraie couverture nuageuse (`cloud_cover`) pour les tests de
# racine unitaire et les tableaux de corrélation, et `observabilite` (part
# annuelle d'heures d'observation effective) comme instrument du modèle IV
# diagnostique (retiré en V33, rétabli en V45 : colonnes 3-4 du tableau
# comparaison_modeles et tests diagnostiques ; il n'alimente aucune autre sortie).
instrument_composite = pd.read_csv(
    os.path.join(baseDir, "donnees_meteo",
                 "instrument_composite_nunavut_annuel.csv")
)


DONNEES_CANADA['Nom_Fr'] = DONNEES_CANADA['Nom_Fr'].replace(
    'Île-du-Prince-Édouard',
    'Île du Prince-Édouard'
)


#%% DOLLARS ENCHAINES 2017

####################################################################################
### MANIPULATION DES DONNÉES
#####################################################################################

################################## CONVERSION VARIABLE EN NUMERIQUE

vars_EN = [
    "PIB_EN_2017","PIB", "VAEMP", "VAEM", "VAF", "VAOA", 
    "VAEMP_EN_2017", "VAEM_EN_2017", "VAF_EN_2017", "VAOA_EN_2017","VANC",
    "SAMP", "SAM", "DI_MINIER", "EXP_MV_CM", "AMEN_CM","SAMP_EN_2017",
    "IMM_CM", "REP_CM","RMUS", "RHBUS", "RBUS", "TAUSCAD","DIMBUS","DIMUS",
    "DIHBUS","DIBUS","DIBRUS"
]

for col in vars_EN:
    if col in DONNEES_NUNAVUT.columns:
        DONNEES_NUNAVUT[col] = (
            DONNEES_NUNAVUT[col]
            .astype(str)
            .str.replace("\xa0", "", regex=False)  # espace insécable
            .str.replace(" ", "", regex=False)
            .str.replace(",", ".", regex=False)
        )
        DONNEES_NUNAVUT[col] = pd.to_numeric(DONNEES_NUNAVUT[col], errors="coerce")
        
##############################   CALCUL IPC AJUSTE

DONNEES_NUNAVUT["IPCAJUSTE"] = (
    DONNEES_NUNAVUT["IPCN"] /
    DONNEES_NUNAVUT.loc[DONNEES_NUNAVUT["Annee"] == 2017, "IPCN"].values[0]
)

########## CONVERSION DOLLARS US EN CAD
DONNEES_NUNAVUT["PFR_CA"] = DONNEES_NUNAVUT["PFR_US"] * DONNEES_NUNAVUT["TAUSCAD"]
DONNEES_NUNAVUT["PPET_CA"] = DONNEES_NUNAVUT["PPET_US"] * DONNEES_NUNAVUT["TAUSCAD"]

DONNEES_NUNAVUT["RMBCA"] = DONNEES_NUNAVUT["RMBUS"] * DONNEES_NUNAVUT["TAUSCAD"]
DONNEES_NUNAVUT["RMCA"]  = DONNEES_NUNAVUT["RMUS"]  * DONNEES_NUNAVUT["TAUSCAD"]
DONNEES_NUNAVUT["RHBCA"] = DONNEES_NUNAVUT["RHBUS"] * DONNEES_NUNAVUT["TAUSCAD"]
DONNEES_NUNAVUT["RBCA"]  = DONNEES_NUNAVUT["RBUS"]  * DONNEES_NUNAVUT["TAUSCAD"]

DONNEES_NUNAVUT["DIMBCA"] = DONNEES_NUNAVUT["DIMBUS"] * DONNEES_NUNAVUT["TAUSCAD"]
DONNEES_NUNAVUT["DIMCA"]  = DONNEES_NUNAVUT["DIMUS"]  * DONNEES_NUNAVUT["TAUSCAD"]
DONNEES_NUNAVUT["DIHBCA"] = DONNEES_NUNAVUT["DIHBUS"] * DONNEES_NUNAVUT["TAUSCAD"]
DONNEES_NUNAVUT["DIBCA"]  = DONNEES_NUNAVUT["DIBUS"]  * DONNEES_NUNAVUT["TAUSCAD"]
DONNEES_NUNAVUT["DIBRCA"]  = DONNEES_NUNAVUT["DIBRUS"]  * DONNEES_NUNAVUT["TAUSCAD"]

##### CALCUL DE LA VALEUR DE LA PRODUCTION
DONNEES_NUNAVUT["GPMB_CAD"] = DONNEES_NUNAVUT["GPMB_O"] * DONNEES_NUNAVUT["POR_CA"]
DONNEES_NUNAVUT["GPM_CAD"]  = DONNEES_NUNAVUT["GPM_O"]  * DONNEES_NUNAVUT["POR_CA"]
DONNEES_NUNAVUT["GPHB_CAD"] = DONNEES_NUNAVUT["GPHB_O"] * DONNEES_NUNAVUT["POR_CA"]
DONNEES_NUNAVUT["IPB_CAD"]  =  DONNEES_NUNAVUT["IPB_T"] * DONNEES_NUNAVUT["PFR_CA"]

## CALCUL PRODUCTION D'OR EN OUNCE
DONNEES_NUNAVUT["GPNV_O"] = (
    DONNEES_NUNAVUT["GPMB_O"] +
    DONNEES_NUNAVUT["GPM_O"] +
    DONNEES_NUNAVUT["GPHB_O"]
)

#%% INTERPOLATION DES DONNEES DE STATISTIQUE CANADA ANNEE 2023 ET 2024
##########################################################################################
## conversion donnée pib en dollars enchainé en dollars courant de 2022 à 2024
##############################################################################################

# Filtrer période d’estimation
DONNEES_NUNAVUT_2000_2022 = DONNEES_NUNAVUT[
    (DONNEES_NUNAVUT["Annee"] >= 2000) &
    (DONNEES_NUNAVUT["Annee"] <= 2022)
]

# Liste des variables à traiter. VAEMP et VAEM ne sont PAS estimées :
# elles sont recomposées plus bas à partir de leurs composantes, de sorte que
# les identités comptables VAEM = VAOA + VAF et VAEMP = VAEM + SAMP restent
# exactes sur les années interpolées comme elles le sont sur les années
# observées (écart nul de 2009 à 2022).
variables = ["PIB", "VAOA", "VAF", "SAMP"]

models = {}

for var in variables:

    # Conversion numérique explicite (évite dtype object)
    Y_EN = pd.to_numeric(DONNEES_NUNAVUT_2000_2022[var], errors='coerce')
    X_EN = pd.to_numeric(DONNEES_NUNAVUT_2000_2022[f"{var}_EN_2017"], errors='coerce')

    # Supprimer les lignes avec NaN dans Y ou X
    _mask_valid = Y_EN.notna() & X_EN.notna()
    Y_EN = Y_EN[_mask_valid]
    X_EN = X_EN[_mask_valid]
    X_EN = sm.add_constant(X_EN)

    # Estimation avec covariance robuste (HC3)
    model = sm.OLS(Y_EN, X_EN).fit(cov_type='HC3')
    models[var] = model

    print(f"\n===== Résultats pour {var} =====")
    print(model.summary())


# Prédiction pour 2023-2024
mask_future = DONNEES_NUNAVUT["Annee"].isin([2023, 2024])

for var in variables:

    X_future = pd.to_numeric(
        DONNEES_NUNAVUT.loc[mask_future, f"{var}_EN_2017"], errors='coerce'
    )
    X_future = sm.add_constant(X_future)

    pred = models[var].predict(X_future)

    DONNEES_NUNAVUT.loc[mask_future, var] = pred

# Recomposition des deux agrégats dérivés, au lieu d'une interpolation
# séparée qui romprait les identités comptables.
DONNEES_NUNAVUT.loc[mask_future, "VAEM"] = (
    DONNEES_NUNAVUT.loc[mask_future, ["VAOA", "VAF"]].sum(axis=1)
)
DONNEES_NUNAVUT.loc[mask_future, "VAEMP"] = (
    DONNEES_NUNAVUT.loc[mask_future, ["VAOA", "VAF", "SAMP"]].sum(axis=1)
)

# Contrôle : les identités doivent être exactes sur toute la période.
_id1 = (DONNEES_NUNAVUT["VAEM"] - DONNEES_NUNAVUT[["VAOA", "VAF"]].sum(axis=1)).abs()
_id2 = (DONNEES_NUNAVUT["VAEMP"] - DONNEES_NUNAVUT[["VAOA", "VAF", "SAMP"]].sum(axis=1)).abs()
_ann_id = DONNEES_NUNAVUT["Annee"].between(2009, 2024)
assert (_id1[_ann_id].fillna(0) < 0.05).all(), \
    "identité VAEM = VAOA + VAF rompue sur 2009-2024"
assert (_id2[_ann_id].fillna(0) < 0.05).all(), \
    "identité VAEMP = VAOA + VAF + SAMP rompue sur 2009-2024"
print("  \u2714 Identités comptables vérifiées sur 2009-2024 : "
      "VAEM = VAOA + VAF et VAEMP = VAEM + SAMP")

# Années OBSERVÉES où la source rompt l'identité VAEM = VAOA + VAF :
# elle y inscrit une extraction qui n'est ni de l'or ni du fer
# (diamants ; mine Jericho en 2006-2008), étrangère au panel des cinq sites.
# La liste est calculée et affichée en console (la note du tableau
# d'interpolation ne la reprend plus).
_ann_id_rompue = sorted(DONNEES_NUNAVUT.loc[
    (_id1.fillna(0) >= 0.05) & DONNEES_NUNAVUT["VAEM"].notna(), "Annee"
].astype(int))
_txt_id_rompue = ", ".join(str(_a) for _a in _ann_id_rompue)
print("    identité VAEM = VAOA + VAF rompue sur les années observées : "
      + (_txt_id_rompue or "aucune"))


# =============================================================================
# TABLE STARGAZER — 4 régressions d'interpolation (dollars nominaux ~ chaînés)
# =============================================================================
# Modèle par variable :  Y (nominal, courant) = α + β · X (chaîné 2017) + ε
# Estimateur : MCO, covariance HC3 (robuste à l'hétéroscédasticité).
# Période d'estimation : 2000–2022. Prédiction utilisée pour 2023–2024.
#
# Pour obtenir une présentation compacte (1 seule ligne de pente partagée par
# les 4 colonnes), on refit chaque modèle avec un nom de colonne unifié
# `XEN2017`. Le dict `models` original (utilisé pour la prédiction ci-dessus)
# reste intact.
# =============================================================================
models_star = {}
for var in variables:
    _y_s = pd.to_numeric(DONNEES_NUNAVUT_2000_2022[var], errors='coerce')
    _x_s = pd.to_numeric(
        DONNEES_NUNAVUT_2000_2022[f"{var}_EN_2017"], errors='coerce'
    )
    _mask_s = _y_s.notna() & _x_s.notna()
    _y_s = _y_s[_mask_s]
    _x_s = _x_s[_mask_s].rename("XEN2017").to_frame()
    _x_s = sm.add_constant(_x_s)
    models_star[var] = sm.OLS(_y_s, _x_s).fit(cov_type='HC3')

stargazer_interp = Stargazer([models_star[v] for v in variables])
stargazer_interp.title(
    "Interpolation des séries de Statistique Canada pour 2023--2024 -- "
    "régressions MCO du nominal sur le chaîné 2017 (covariance HC3)"
)
stargazer_interp.custom_columns(variables, [1] * len(variables))
stargazer_interp.rename_covariates({
    "const":    "Constante",
    "XEN2017":  "$X$ (chaîné 2017)",
})
stargazer_interp.dependent_variable_name("Variable nominale (dollars courants)")
stargazer_interp.covariate_order(["const", "XEN2017"])
# Période d'estimation de la note, lue sur les échantillons des régressions
_ann_est_interp = DONNEES_NUNAVUT_2000_2022.loc[
    sorted(set().union(*[models_star[v].fittedvalues.index for v in variables])), "Annee"
].astype(int)
stargazer_interp.add_custom_notes([
    "Erreurs-types HC3 entre parenthèses.",
    "Chaque colonne régresse la série en dollars courants sur la même série en "
    "dollars enchaînés de 2017 ($X$), sur "
    f"{_ann_est_interp.min()}--{_ann_est_interp.max()}"
    " (éq.~\\eqref{eq:ext_pred}).",
])

# Export HTML
_path_interp_html = os.path.join(
    tab_dir, "stargazer_interpolation_StatCan.html"
)
try:
    with open(_path_interp_html, "w", encoding="utf-8") as _f:
        _f.write(stargazer_interp.render_html())
    print(f"\n  ✔ Stargazer interpolation HTML exporté : {_path_interp_html}")
except Exception as _e:
    print(f"  ⚠ Export HTML interpolation échoué : {_e}")

# Notes personnalisées des tableaux Stargazer : render_latex() les écrit en
# cellules « \multicolumn{n}{r}\textit{…} », qui ne passent pas à la ligne ; une
# note longue élargit alors le tabular au-delà de la page. On les place sous le
# tableau, dans un paragraphe de la largeur du texte : étiquette « Note : » en
# italique, texte en romain. La rangée des seuils de significativité que
# Stargazer écrit dans le tabular (« \textit{Note:} & \multicolumn{n}{r}{…} »)
# en est retirée et clôt la note ; les seuils sont lus sur cette rangée et
# écrits à la française. Un tableau sans note personnalisée est rendu tel quel.
def _notes_stargazer_sous_tableau(_tex):
    import re as _re
    _pat = _re.compile(r'^\s*\\multicolumn\{\d+\}\{r\}\\textit\{(.*)\}\s*\\\\\s*$')
    _pat_sig = _re.compile(r'^\s*\\textit\{Note:\}\s*&\s*\\multicolumn\{\d+\}\{r\}\{(.*)\}\s*\\\\\s*$')
    _lignes = _tex.split('\n')
    _notes = [_m.group(1).strip() for _m in map(_pat.match, _lignes) if _m]
    if not _notes:
        return _tex
    _seuils, _out = '', []
    for _l in _lignes:
        _m_sig = _pat_sig.match(_l)
        if _m_sig:
            # « $^{**}$p$<$0.05 » -> « $^{**}$\,p~$<$~0{,}05 »
            _seuils = ' ; '.join(
                _et + '\\,p~$<$~' + _s.replace('.', '{,}')
                for _et, _s in _re.findall(r'(\$\^\{\*+\}\$)p\$<\$([\d.]+)', _m_sig.group(1)))
        elif not _pat.match(_l):
            _out.append(_l)
    _bloc = ('\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize \\textit{Note :} '
             + ' '.join(_notes) + ('\\par ' + _seuils + '.' if _seuils else '')
             + '\n\\end{minipage}')
    return '\n'.join(_out).replace('\\end{tabular}', '\\end{tabular}\n' + _bloc, 1)

# Stargazer écrit ses libellés en anglais et le point décimal. On francise
# le LaTeX produit (après _notes_stargazer_sous_tableau) de tous les tableaux
# Stargazer : libellés automatiques traduits, ddl et seuils de significativité
# à la française, virgule décimale {,} et espace fine des milliers dans les
# cellules (lignes à « & »), comme _fmt_fr. Les dimensions LaTeX
# (« \\[-1.8ex] », « 0.5\textwidth ») ne sont pas touchées.
def _franciser_stargazer(_tex):
    import re as _re
    for _a, _b in [("Dependent variable:", "Variable dépendante :"),
                   ("Adjusted $R^2$", "R$^{2}$ ajusté"),
                   (" $R^2$ &", " R$^{2}$ &"),
                   ("Residual Std. Error", "Erreur-type des résidus"),
                   ("F Statistic", "Statistique F"),
                   ("\\textit{Note:}", "\\textit{Note :}")]:
        _tex = _tex.replace(_a, _b)
    # degrés de liberté : « (df=9) » -> « (ddl = 9) », « (df=3; 9) » -> « (ddl = 3 ; 9) »
    _tex = _re.sub(r'\(df=(\d+); (\d+)\)', r'(ddl = \1 ; \2)', _tex)
    _tex = _re.sub(r'\(df=(\d+)\)', r'(ddl = \1)', _tex)
    # seuils de significativité : « p$<$0{,}1 ; $^{**}$p$<$0{,}05 ; … »
    _tex = _re.sub(r'(?<! ); \$\^\{', ' ; $^{', _tex)
    _tex = _re.sub(r'(?m)^( *)Const(?= &)', r'\1Constante', _tex)
    def _nb(_m):
        return (f"{int(_m.group(1)):,}".replace(",", "\\,")
                + "{,}" + _m.group(2))
    _tex = '\n'.join(_re.sub(r'(\d+)\.(\d+)(?!\d|ex|em|pt|cm|mm|\\)', _nb, _l)
                     if '&' in _l else _l
                     for _l in _tex.split('\n'))
    # largeur plafonnée à celle de la page : les libellés français (« Erreur-type des
    # résidus », « (ddl = 1 ; 21) ») élargissent les colonnes par rapport à Stargazer
    _tex = _tex.replace("\\begin{tabular}",
                        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
                        "\\begin{tabular}", 1)
    _tex = _tex.replace("\\end{tabular}", "\\end{tabular}}", 1)
    return _tex

# Export LaTeX (avec \footnotesize et label injectés)
_path_interp_tex = os.path.join(
    tab_dir, "stargazer_interpolation_StatCan.tex"
)
try:
    _latex_interp = stargazer_interp.render_latex()
    _latex_interp = _notes_stargazer_sous_tableau(_latex_interp)
    _latex_interp = _franciser_stargazer(_latex_interp)
    _latex_interp = _latex_interp.replace(
        r"\begin{tabular}",
        r"\footnotesize" + "\n" + r"\begin{tabular}",
    )
    _latex_interp = _latex_interp.replace(
        r"\end{table}",
        r"  \label{tab:interpolation_statcan_2023_2024}" + "\n" + r"\end{table}",
    )
    with open(_path_interp_tex, "w", encoding="utf-8") as _f:
        _f.write(_latex_interp)
    print(f"  ✔ Stargazer interpolation LaTeX exporté : {_path_interp_tex}")
except Exception as _e:
    print(f"  ⚠ Export LaTeX interpolation échoué : {_e}")


#%% MANIPULATION DES DONNEES
#########################################################################
# CALCUL DE LA VALEUR PRODUCTION ET DU REVENU  MINIÈRE NUNAVUT
################################################################################


DONNEES_NUNAVUT["PROD_MINE_CAD"] = (
    DONNEES_NUNAVUT["GPMB_CAD"] +
    DONNEES_NUNAVUT["GPM_CAD"] +
    DONNEES_NUNAVUT["GPHB_CAD"] +
    DONNEES_NUNAVUT["IPB_CAD"]
)

DONNEES_NUNAVUT["RMINE"] = (
    DONNEES_NUNAVUT["RMBCA"] +
    DONNEES_NUNAVUT["RMCA"] +
    DONNEES_NUNAVUT["RHBCA"] +
    DONNEES_NUNAVUT["RBCA"]
)

########################################################################################
##### CALCUL DOLLARS ENCHAINÉS EN 2017
######################################################################################
DONNEES_NUNAVUT = DONNEES_NUNAVUT [
     (DONNEES_NUNAVUT["Annee"] >= 2000) &
     (DONNEES_NUNAVUT["Annee"] <= 2024)
 ]

LISTE = [
    "PIB_EN","VAEMP_EN","VAEM_EN","VAF_EN","VAOA_EN",
    "SAMP_EN","SAM_EN","DI_MINIER_EN","EXP_MV_CM_EN",
    "AMEN_CM_EN","IMM_CM_EN","REP_CM_EN","RMBCA_EN",
    "RMCA_EN","RHBCA_EN","RBCA_EN","PROD_MINE_CAD_EN",
    "GPMB_CAD_EN","GPM_CAD_EN","GPHB_CAD_EN",
    "IPB_CAD_EN","POR_CA","POP","RMINE_EN","DIMBCA_EN","DIMCA_EN",
    "DIHBCA_EN","DIBCA_EN","DIBRCA_EN"
]

# appliquer : var_EN = var / IPCAJUSTE si pas déjà fait
for var in LISTE:
    if var not in DONNEES_NUNAVUT.columns:
        DONNEES_NUNAVUT[var] = DONNEES_NUNAVUT[var.replace("_EN", "")] / DONNEES_NUNAVUT["IPCAJUSTE"]

    
LISTE_1 = [
    "PIB_EN","VAEMP_EN","VAEM_EN","VAF_EN","VAOA_EN",
    "SAMP_EN","SAM_EN","DI_MINIER_EN","PROD_MINE_CAD_EN",
    "GPMB_CAD_EN","GPM_CAD_EN","GPHB_CAD_EN",
    "IPB_CAD_EN","POR_CA","POP","RMINE_EN"
]
for var in LISTE_1:
    x = DONNEES_NUNAVUT[var]

    # Différences simples
    DONNEES_NUNAVUT[f"Diff_{var}"] = x.diff()

    # Log : gestion des zéros
    if (x <= 0).any():
        DONNEES_NUNAVUT[f"Log_{var}"] = np.log(x + 1)
        DONNEES_NUNAVUT[f"Diff_Log_{var}"] = np.log(x + 1).diff()
    else:
        DONNEES_NUNAVUT[f"Log_{var}"] = np.log(x)
        DONNEES_NUNAVUT[f"Diff_Log_{var}"] = np.log(x).diff()

    
  
#################################################################################
# FONCTION POUR CALCULER LOG DIFF ET TAUX DE CROISSANCE
#########################################################################
def compute_log_and_diff(nom_base, value_col, group_col):
    """
    Ajoute :
       - log(value_col)
       - diff(value_col) par groupe
       - diff(log) par groupe
    """
    # Remplacer zeros / valeurs négatives (comme en MATLAB)
    clean_col = nom_base[value_col].copy()
    clean_col[clean_col <= 0] = 1e-10

    # Ajouter log
    nom_base[f"Log_{value_col}"] = np.log(clean_col)

    # Trier pour un calcul correct
    nom_base = nom_base.sort_values([group_col, "Annee"])

    # Différences par groupe
    nom_base[f"Diff_{value_col}"] = nom_base.groupby(group_col)[value_col].diff()
    nom_base[f"Diff_Log_{value_col}"] = nom_base.groupby(group_col)[f"Log_{value_col}"].diff()

    return nom_base

def compute_log_and_diff_lum(nom_base, value_col, group_col):
    """
    Ajoute :
       - log(value_col)
       - diff(value_col) par groupe
       - diff(log) par groupe
    """
    # Remplacer zeros / valeurs négatives (comme en MATLAB)
    clean_col = nom_base[value_col].copy()
    clean_col[clean_col <= 0] = 1

    # Ajouter log
    nom_base[f"Log_{value_col}"] = np.log(clean_col)

    # Trier pour un calcul correct
    nom_base = nom_base.sort_values([group_col, "Annee"])

    # Différences par groupe
    nom_base[f"Diff_{value_col}"] = nom_base.groupby(group_col)[value_col].diff()
    nom_base[f"Diff_Log_{value_col}"] = nom_base.groupby(group_col)[f"Log_{value_col}"].diff()

    return nom_base


########################    CONVERSION EN LOG DIFF ET TAUX DE CROISSANCE

VIIRS_CANADA_REGION = compute_log_and_diff_lum(
    VIIRS_CANADA_REGION, value_col="VIIRS_SUM", group_col="Nom_Fr"
)


VIIRS_CANADA_REGION_Filt_03 = compute_log_and_diff_lum(
    VIIRS_CANADA_REGION_Filt_03, value_col="VIIRS_SUM_F", group_col="Nom_Fr"
)


VIIRS_CANADA_REGION_RESAMPL = compute_log_and_diff_lum(
    VIIRS_CANADA_REGION_RESAMPL, value_col="VIIRS_SUM_RESAMPL", group_col="Nom_Fr"
)

DMSP_CANADA_REGION = compute_log_and_diff_lum(
    DMSP_CANADA_REGION, value_col="DMSP_SUM", group_col="Nom_Fr"
)


VIIRS_NUNAVUT_MINE_VILLE = compute_log_and_diff_lum(
    VIIRS_NUNAVUT_MINE_VILLE, value_col="VIIRS_SUM_RESAMPL", group_col="Nom"
)


VIIRS_NUNAVUT_MINE_VILLE_RESAMPL = compute_log_and_diff_lum(
    VIIRS_NUNAVUT_MINE_VILLE_RESAMPL, 
    value_col="VIIRS_SUM_RESAMPL", 
    group_col="Nom"
)


DMSP_NUNAVUT_MINE_VILLE = compute_log_and_diff_lum(
    DMSP_NUNAVUT_MINE_VILLE, value_col="DMSP_SUM", group_col="Nom"
)


##########################################################################################
#     SELECTION DES DONNÉES DES CINQ MINES
##############################################################################################

# Liste des mines à garder
mines_selection = [
    'Mine_Meliadine',
    'Mine_Meadowbank',
    'Mine_Hope_Bay',
    'Mine_Baffinland',
    'Mine_Goose'
]

# Filtrer la base
DMSP_NUNAVUT_MINE = DMSP_NUNAVUT_MINE_VILLE[
    DMSP_NUNAVUT_MINE_VILLE["Nom"].isin(mines_selection)
].copy()



# Filtrer la base
VIIRS_NUNAVUT_MINE = VIIRS_NUNAVUT_MINE_VILLE[
    VIIRS_NUNAVUT_MINE_VILLE["Nom"].isin(mines_selection)
].copy()



# Filtrer la base
VIIRS_NUNAVUT_MINE_RESAMPL = VIIRS_NUNAVUT_MINE_VILLE_RESAMPL[
    VIIRS_NUNAVUT_MINE_VILLE_RESAMPL["Nom"].isin(mines_selection)
].copy()



#########################################################################
####         GESTION DES DONNÉES DU CANADA
######################################################################
TABLE_IPCAJUSTE = DONNEES_NUNAVUT[['Annee', 'IPCAJUSTE']].copy()
DONNEES_CANADA = pd.merge(
    DONNEES_CANADA,
    TABLE_IPCAJUSTE,
    on='Annee',
    how='left'
)
### CONVERSION EN DONNÉE NUMERIQUE
DONNEES_CANADA['PIB'] = pd.to_numeric(DONNEES_CANADA['PIB'], errors='coerce')
DONNEES_CANADA['VAEMP'] = pd.to_numeric(DONNEES_CANADA['VAEMP'], errors='coerce')


#### CONVERSION EN DOLLARS ENCHAINÉS
DONNEES_CANADA['PIB_EN'] = DONNEES_CANADA['PIB'] / DONNEES_CANADA['IPCAJUSTE']
DONNEES_CANADA['VAEMP_EN'] = DONNEES_CANADA['VAEMP'] / DONNEES_CANADA['IPCAJUSTE']

### TRI DES DONNÉES
DONNEES_CANADA = DONNEES_CANADA.sort_values(
    ['Nom_Fr', 'Annee']
).reset_index(drop=True)

### CALCUL LOG DIFF ET TAUX DE CROISSANCE
DONNEES_CANADA['Log_PIB_EN'] = np.log(DONNEES_CANADA['PIB_EN'])
DONNEES_CANADA['Diff_PIB_EN'] = DONNEES_CANADA.groupby('Nom_Fr')['PIB_EN'].diff()
DONNEES_CANADA['Diff_Log_PIB_EN'] = DONNEES_CANADA.groupby('Nom_Fr')['Log_PIB_EN'].diff()
DONNEES_CANADA['Log_VAEMP_EN'] = np.log(DONNEES_CANADA['VAEMP_EN'])
DONNEES_CANADA['Diff_VAEMP_EN'] = DONNEES_CANADA.groupby('Nom_Fr')['VAEMP_EN'].diff()
DONNEES_CANADA['Diff_Log_VAEMP_EN'] = DONNEES_CANADA.groupby('Nom_Fr')['Log_VAEMP_EN'].diff()

POPULATION['Log_EMPL'] = np.log(POPULATION['EMPL'])
POPULATION['Diff_EMPL'] = POPULATION['EMPL'].diff()
POPULATION['Diff_Log_EMPL'] = POPULATION['Log_EMPL'].diff()
##########################################################################################
#     SELECTION DES DONNÉES DU NUNAVUT
##############################################################################################

# DONNÉES VIIRS
VIIRS_NUNAVUT = VIIRS_CANADA_REGION[VIIRS_CANADA_REGION["Nom_Fr"] == "Nunavut"]
VIIRS_NUNAVUT_RESAMPL = VIIRS_CANADA_REGION_RESAMPL[VIIRS_CANADA_REGION_RESAMPL["Nom_Fr"] == "Nunavut"]

# DONNÉES DMSP
DMSP_NUNAVUT = DMSP_CANADA_REGION[DMSP_CANADA_REGION["Nom_Fr"] == "Nunavut"]



DONNEES_NUNAVUT_2012_2024 = DONNEES_NUNAVUT [
     (DONNEES_NUNAVUT["Annee"] >= 2012) &
     (DONNEES_NUNAVUT["Annee"] <= 2024)
 ]

DONNEES_NUNAVUT_2000_2011 = DONNEES_NUNAVUT [
     (DONNEES_NUNAVUT["Annee"] >= 2000) &
     (DONNEES_NUNAVUT["Annee"] <= 2011)
 ]

POPULATION_2009_2024 = POPULATION[(POPULATION["Annee"] >= 2009) & (POPULATION["Annee"] <= 2024)]
POPULATION_2000_2024 = POPULATION[(POPULATION["Annee"] >= 2000) & (POPULATION["Annee"] <= 2024)]
POPULATION_2005_2024 = POPULATION[(POPULATION["Annee"] >= 2005) & (POPULATION["Annee"] <= 2024)]

NUNAVUT_DM = DMSP_CANADA_REGION[DMSP_CANADA_REGION['Nom_Fr'] == 'Nunavut']  # Ajustez le nom exact si nécessaire
NUNAVUT_VI = VIIRS_CANADA_REGION_RESAMPL[VIIRS_CANADA_REGION_RESAMPL['Nom_Fr'] == 'Nunavut']  # Ajustez le nom exact si nécessaire



#%% MACHINE LEARNING CONVERSION
###############################################################################################################
                                #### Modele conversion DMSP en VIIRS CANADA
###########################################################################################################

###################################### --- Filtrer données 2013 ---
DMSP_2013 = DMSP_CANADA_REGION[(DMSP_CANADA_REGION["Annee"] >= 2013) & (DMSP_CANADA_REGION["Annee"] <= 2013)]
VIIRS_2013 = VIIRS_CANADA_REGION_RESAMPL[(VIIRS_CANADA_REGION_RESAMPL["Annee"] >= 2013) & (VIIRS_CANADA_REGION_RESAMPL["Annee"] <= 2013)]

# --- Jointure interne sur Nom_Fr ---
DATA_2013 = pd.merge(DMSP_2013[["Nom_Fr", "DMSP_SUM","Log_DMSP_SUM", "Longitude", "Latitude", "AREA"]], VIIRS_2013[["Nom_Fr","VIIRS_SUM_RESAMPL", "Log_VIIRS_SUM_RESAMPL"]], on="Nom_Fr", how="inner")

print(DATA_2013.head())

# --- Enlever NaN ou ±inf ---
mask_valide = np.isfinite(DATA_2013["DMSP_SUM"]) & np.isfinite(DATA_2013["Log_VIIRS_SUM_RESAMPL"])
DATA_2013 = DATA_2013[mask_valide].reset_index(drop=True)

#DMSP_X =  DMSP_CANADA_REGION[["DMSP_SUM", "X", "Y" ]]

DATA_2013.describe()


################################# CREATION MODEL MACHINE LEARNING

model = LinearRegression()

# Split des données
X_train, X_test, y_train, y_test = train_test_split(
    DATA_2013[["Log_DMSP_SUM", "Longitude", "Latitude"]], 
    DATA_2013[["Log_VIIRS_SUM_RESAMPL"]], 
    test_size=0.2, 
    random_state=2  # REPLICABILITÉ
)

model.fit(X_train,y_train)
# Score sur le train
train_score = model.score(X_train, y_train)
print("Train R² :", train_score)

# Score sur le test (vraie évaluation)
test_score = model.score(X_test, y_test)
print("Test  R² :", test_score)

kf = KFold(n_splits=2, shuffle=True, random_state=2)  # REPLICABILITÉ : même graine que le split train/test et que le modèle sans coordonnées

cv_scores = cross_val_score(
    model,
    DATA_2013[["Log_DMSP_SUM", "Longitude", "Latitude"]],
    DATA_2013["Log_VIIRS_SUM_RESAMPL"],
    scoring='r2',
    cv=kf
)

print("Scores CV :", cv_scores)
print("Moyenne CV R² :", cv_scores.mean())

################################################## PREDICTION AVEC VERIFICATION

model.fit(DATA_2013[["Log_DMSP_SUM", "Longitude", "Latitude"]],DATA_2013[["Log_VIIRS_SUM_RESAMPL"]])
model.score(DATA_2013[["Log_DMSP_SUM", "Longitude", "Latitude"]],DATA_2013[["Log_VIIRS_SUM_RESAMPL"]])
Log_predictions = model.predict(DATA_2013[["Log_DMSP_SUM", "Longitude", "Latitude"]]).reshape(-1,1)
predictions=np.exp(Log_predictions)
print(predictions)




#%% CONVERSION DMSP 2000 - 2012 en VIIRS

########################################################################################################
################## CONVERSION DMSP 2000 - 2012 en VIIRS
########################################################################################################

#################################################### DONNEES MINES
##########  CONVERSION DMSP MINE EN VIIRS
Log_VIIRS_predictions_mine = model.predict( DMSP_NUNAVUT_MINE[["Log_DMSP_SUM", "Longitude", "Latitude"]]).reshape(-1,1)
DMSP_NUNAVUT_MINE["VIIRS_SUM_RESAMPL"] = np.exp(Log_VIIRS_predictions_mine)

######################### SELECTION ANNEE 2000 A 2011
DMSP_NUNAVUT_MINE_2000_2011 = DMSP_NUNAVUT_MINE[
    (DMSP_NUNAVUT_MINE["Annee"] >= 2000) &
    (DMSP_NUNAVUT_MINE["Annee"] <= 2011)
]

######################## COMBINER DONNEES DMSP ET VIIRS MINE
DMSP_VIIRS_MINE_2000_2024 = pd.concat([DMSP_NUNAVUT_MINE_2000_2011[['Nom', 'Annee', 'VIIRS_SUM_RESAMPL']], VIIRS_NUNAVUT_MINE_RESAMPL[['Nom', 'Annee', 'VIIRS_SUM_RESAMPL']]], ignore_index=True)

############################################## CALCULE LOG DIFF ET TAUX DE CROISSANCE
DMSP_VIIRS_MINE_2000_2024 = compute_log_and_diff(
    DMSP_VIIRS_MINE_2000_2024, value_col="VIIRS_SUM_RESAMPL", group_col="Nom"
)


######################## COMBINER DONNEES DMSP ET VIIRS MINE + VILLE (2000-2024)
##########  CONVERSION DMSP MINE_VILLE EN VIIRS (2000-2011)
Log_VIIRS_pred_mv = model.predict(
    DMSP_NUNAVUT_MINE_VILLE[["Log_DMSP_SUM", "Longitude", "Latitude"]]
).reshape(-1, 1)
DMSP_NUNAVUT_MINE_VILLE["VIIRS_SUM_RESAMPL"] = np.exp(Log_VIIRS_pred_mv)

DMSP_NUNAVUT_MINE_VILLE_2000_2011 = DMSP_NUNAVUT_MINE_VILLE[
    (DMSP_NUNAVUT_MINE_VILLE["Annee"] >= 2000) &
    (DMSP_NUNAVUT_MINE_VILLE["Annee"] <= 2011)
]

DMSP_VIIRS_MINE_VILLE_2000_2024 = pd.concat([
    DMSP_NUNAVUT_MINE_VILLE_2000_2011[['Nom', 'Annee', 'VIIRS_SUM_RESAMPL']],
    VIIRS_NUNAVUT_MINE_VILLE_RESAMPL[['Nom', 'Annee', 'VIIRS_SUM_RESAMPL']]
], ignore_index=True)

DMSP_VIIRS_MINE_VILLE_2000_2024 = compute_log_and_diff(
    DMSP_VIIRS_MINE_VILLE_2000_2024, value_col="VIIRS_SUM_RESAMPL", group_col="Nom"
)

################ SOMME ANNUELLE DES DN POUR LES MINES (mines_selection)
DN_SUM_MINE_ANNUEL = (
    DMSP_VIIRS_MINE_VILLE_2000_2024[
        DMSP_VIIRS_MINE_VILLE_2000_2024["Nom"].isin(mines_selection)
    ]
    .groupby("Annee")["VIIRS_SUM_RESAMPL"]
    .sum()
    .reset_index()
    .rename(columns={"VIIRS_SUM_RESAMPL": "VIIRS_SUM_MINE_ANNUEL"})
    .sort_values("Annee")
    .reset_index(drop=True)
)

DN_SUM_MINE_ANNUEL["Log_VIIRS_SUM_MINE_ANNUEL"] = np.log(
    DN_SUM_MINE_ANNUEL["VIIRS_SUM_MINE_ANNUEL"].clip(lower=1e-10)
)
DN_SUM_MINE_ANNUEL["Diff_Log_VIIRS_SUM_MINE_ANNUEL"] = (
    DN_SUM_MINE_ANNUEL["Log_VIIRS_SUM_MINE_ANNUEL"].diff()
)


######################################################### DONNEES NUNAVUT

##########  CONVERSION DMSP NUNAVUT EN VIIRS
Log_VIIRS_predictions = model.predict( DMSP_CANADA_REGION[["Log_DMSP_SUM", "Longitude", "Latitude" ]]).reshape(-1,1)
print(DMSP_CANADA_REGION)
DMSP_CANADA_REGION["VIIRS_SUM_RESAMPL"] = np.exp(Log_VIIRS_predictions)


####################### SELECTION DONNEE 2000 A 2011
DMSP_CANADA_REGION_2000_2011 = DMSP_CANADA_REGION[
    (DMSP_CANADA_REGION["Annee"] >= 2000) &
    (DMSP_CANADA_REGION["Annee"] <= 2011)
]

############# SELECTION DONNEES NUNAVUT
DMSP_NUNAVUT_2000_2011 = DMSP_CANADA_REGION_2000_2011[DMSP_CANADA_REGION_2000_2011["Nom_Fr"] == "Nunavut"]

# Combiner les deux DataFrames
DMSP_VIIRS_2000_2024 = pd.concat([DMSP_CANADA_REGION_2000_2011[['Nom_Fr', 'Annee', 'VIIRS_SUM_RESAMPL']], VIIRS_CANADA_REGION_RESAMPL[['Nom_Fr', 'Annee', 'VIIRS_SUM_RESAMPL']]], ignore_index=True)

print(DMSP_VIIRS_2000_2024.head())
print(DMSP_VIIRS_2000_2024.tail())


DMSP_VIIRS_2000_2024 = compute_log_and_diff(
    DMSP_VIIRS_2000_2024, value_col="VIIRS_SUM_RESAMPL", group_col="Nom_Fr"
)

########################## TRI DES DONNÉES

DMSP_VIIRS_2000_2024_NUNAVUT = DMSP_VIIRS_2000_2024[DMSP_VIIRS_2000_2024["Nom_Fr"] == "Nunavut"]
print(DMSP_VIIRS_2000_2024_NUNAVUT.head())


#%% ROBUSTESSE — CALIBRATION SANS COORDONNÉES GÉOGRAPHIQUES
################################################################################
# TEST DE ROBUSTESSE : CONVERSION DMSP → VIIRS SANS COORDONNÉES (Lat/Lon)
#
# Objectif : vérifier que les estimations de luminosité (et donc les PIB
# calculés en aval) ne dépendent pas de manière critique de l'inclusion des
# coordonnées géographiques dans la régression de calibration.
#
# Spécification :
#   - Modèle 1 (référence) : Log_VIIRS ~ Log_DMSP + Longitude + Latitude
#   - Modèle 2 (robustesse) : Log_VIIRS ~ Log_DMSP   (sans coordonnées)
#
# Même échantillon d'entraînement 2013, même split train/test (random_state=2),
# même validation croisée. On compare ensuite les estimations VIIRS pour le
# Nunavut et pour chaque mine sur 2000–2011 (période DMSP convertie).
################################################################################

print("\n" + "=" * 78)
print("  TEST DE ROBUSTESSE — CALIBRATION SANS COORDONNÉES GÉOGRAPHIQUES")
print("=" * 78)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Entraînement du modèle SANS coordonnées
# ─────────────────────────────────────────────────────────────────────────────
_FEATURES_NC = ["Log_DMSP_SUM"]   # NC = "no coordinates"

model_sans_coords = LinearRegression()

X_train_NC, X_test_NC, y_train_NC, y_test_NC = train_test_split(
    DATA_2013[_FEATURES_NC],
    DATA_2013[["Log_VIIRS_SUM_RESAMPL"]],
    test_size=0.2,
    random_state=2,   # même graine que le modèle de référence → comparaison équitable
)

model_sans_coords.fit(X_train_NC, y_train_NC)

train_score_NC = model_sans_coords.score(X_train_NC, y_train_NC)
test_score_NC  = model_sans_coords.score(X_test_NC,  y_test_NC)

print(f"  Train R² (sans coord.) : {train_score_NC:.4f}")
print(f"  Test  R² (sans coord.) : {test_score_NC:.4f}")

kf_NC = KFold(n_splits=2, shuffle=True, random_state=2)
cv_scores_NC = cross_val_score(
    model_sans_coords,
    DATA_2013[_FEATURES_NC],
    DATA_2013["Log_VIIRS_SUM_RESAMPL"],
    scoring="r2",
    cv=kf_NC,
)
print(f"  CV R² moyen (sans coord.) : {cv_scores_NC.mean():.4f}")

# Réajustement sur l'ensemble complet (cohérent avec le modèle de référence)
model_sans_coords.fit(
    DATA_2013[_FEATURES_NC],
    DATA_2013[["Log_VIIRS_SUM_RESAMPL"]],
)

# Coefficients estimés (interprétation)
_coef_NC      = float(model_sans_coords.coef_[0][0])
_intercept_NC = float(model_sans_coords.intercept_[0])
print(f"  Équation (sans coord.) : Log_VIIRS = {_intercept_NC:.4f} + {_coef_NC:.4f} × Log_DMSP")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Prédictions parallèles — Mines, Mine+Ville, Nunavut/Canada
# ─────────────────────────────────────────────────────────────────────────────
# /!\ On stocke les prédictions dans des colonnes suffixées "_SANS_COORDS"
#     pour ne PAS écraser celles du modèle de référence.

# --- Mines (DMSP_NUNAVUT_MINE) ---
_log_pred_mine_NC = model_sans_coords.predict(
    DMSP_NUNAVUT_MINE[_FEATURES_NC]
).reshape(-1, 1)
DMSP_NUNAVUT_MINE["VIIRS_SUM_RESAMPL_SANS_COORDS"] = np.exp(_log_pred_mine_NC)

# --- Mines + Villes (DMSP_NUNAVUT_MINE_VILLE) ---
_log_pred_mv_NC = model_sans_coords.predict(
    DMSP_NUNAVUT_MINE_VILLE[_FEATURES_NC]
).reshape(-1, 1)
DMSP_NUNAVUT_MINE_VILLE["VIIRS_SUM_RESAMPL_SANS_COORDS"] = np.exp(_log_pred_mv_NC)

# --- Régions canadiennes (incl. Nunavut) ---
_log_pred_can_NC = model_sans_coords.predict(
    DMSP_CANADA_REGION[_FEATURES_NC]
).reshape(-1, 1)
DMSP_CANADA_REGION["VIIRS_SUM_RESAMPL_SANS_COORDS"] = np.exp(_log_pred_can_NC)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Tableau comparatif — Métriques d'ajustement
# ─────────────────────────────────────────────────────────────────────────────
_metrics_comp = pd.DataFrame({
    "Métrique": ["R² entraînement", "R² test", "R² CV moyen",
                 "Coef. Log_DMSP", "Coef. Longitude", "Coef. Latitude",
                 "Constante (intercept)"],
    "Avec coordonnées": [
        round(train_score, 4),
        round(test_score, 4),
        round(cv_scores.mean(), 4),
        round(float(model.coef_[0][0]), 4),
        round(float(model.coef_[0][1]), 4),
        round(float(model.coef_[0][2]), 4),
        round(float(model.intercept_[0]), 4),
    ],
    "Sans coordonnées": [
        round(train_score_NC, 4),
        round(test_score_NC, 4),
        round(cv_scores_NC.mean(), 4),
        round(_coef_NC, 4),
        np.nan,
        np.nan,
        round(_intercept_NC, 4),
    ],
})
_metrics_comp["Écart absolu"] = (
    _metrics_comp["Sans coordonnées"] - _metrics_comp["Avec coordonnées"]
)

print("\n  ----- Comparaison des métriques de calibration -----")
print(_metrics_comp.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# 4. Tableau comparatif — Estimations VIIRS pour les mines (période 2000–2011)
# ─────────────────────────────────────────────────────────────────────────────
_mask_mine_period = (
    (DMSP_NUNAVUT_MINE["Annee"] >= 2000)
    & (DMSP_NUNAVUT_MINE["Annee"] <= 2011)
)

_estim_mines_comp = (
    DMSP_NUNAVUT_MINE.loc[_mask_mine_period,
        ["Nom", "Annee",
         "VIIRS_SUM_RESAMPL",            # avec coordonnées
         "VIIRS_SUM_RESAMPL_SANS_COORDS"]
    ]
    .rename(columns={
        "VIIRS_SUM_RESAMPL":             "VIIRS_AVEC_COORDS",
        "VIIRS_SUM_RESAMPL_SANS_COORDS": "VIIRS_SANS_COORDS",
    })
    .sort_values(["Nom", "Annee"])
    .reset_index(drop=True)
)

_estim_mines_comp["Ecart_absolu"] = (
    _estim_mines_comp["VIIRS_SANS_COORDS"]
    - _estim_mines_comp["VIIRS_AVEC_COORDS"]
)
_estim_mines_comp["Ecart_pct"] = (
    100.0 * _estim_mines_comp["Ecart_absolu"]
    / _estim_mines_comp["VIIRS_AVEC_COORDS"].replace(0, np.nan)
)

# Synthèse par mine
_synthese_mines = (
    _estim_mines_comp
    .groupby("Nom")
    .agg(
        VIIRS_AVEC_COORDS_moy=("VIIRS_AVEC_COORDS", "mean"),
        VIIRS_SANS_COORDS_moy=("VIIRS_SANS_COORDS", "mean"),
        Ecart_pct_moy=("Ecart_pct", "mean"),
        Ecart_pct_abs_moy=("Ecart_pct", lambda s: s.abs().mean()),
    )
    .reset_index()
)

print("\n  ----- Estimations VIIRS par mine (moyennes 2000–2011) -----")
print(_synthese_mines.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# 5. Tableau comparatif — Estimation VIIRS pour le Nunavut (2000–2011)
# ─────────────────────────────────────────────────────────────────────────────
_mask_nun_period = (
    (DMSP_CANADA_REGION["Nom_Fr"] == "Nunavut")
    & (DMSP_CANADA_REGION["Annee"] >= 2000)
    & (DMSP_CANADA_REGION["Annee"] <= 2011)
)
_estim_nun_comp = (
    DMSP_CANADA_REGION.loc[_mask_nun_period,
        ["Annee", "VIIRS_SUM_RESAMPL", "VIIRS_SUM_RESAMPL_SANS_COORDS"]
    ]
    .rename(columns={
        "VIIRS_SUM_RESAMPL":             "VIIRS_AVEC_COORDS",
        "VIIRS_SUM_RESAMPL_SANS_COORDS": "VIIRS_SANS_COORDS",
    })
    .sort_values("Annee")
    .reset_index(drop=True)
)
_estim_nun_comp["Ecart_absolu"] = (
    _estim_nun_comp["VIIRS_SANS_COORDS"] - _estim_nun_comp["VIIRS_AVEC_COORDS"]
)
_estim_nun_comp["Ecart_pct"] = (
    100.0 * _estim_nun_comp["Ecart_absolu"]
    / _estim_nun_comp["VIIRS_AVEC_COORDS"].replace(0, np.nan)
)
print("\n  ----- Estimation VIIRS Nunavut — Avec vs Sans coordonnées -----")
print(_estim_nun_comp.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# 6. Export Excel (3 feuilles : métriques, mines, Nunavut)
# ─────────────────────────────────────────────────────────────────────────────
_xl_robust_path = os.path.join(
    tab_dir, "tableau_robustesse_calibration_sans_coords.xlsx"
)
try:
    with pd.ExcelWriter(_xl_robust_path, engine="openpyxl") as _writer:
        _metrics_comp.to_excel(_writer, sheet_name="metriques", index=False)
        _estim_mines_comp.to_excel(_writer, sheet_name="estim_mines", index=False)
        _synthese_mines.to_excel(_writer, sheet_name="synthese_mines", index=False)
        _estim_nun_comp.to_excel(_writer, sheet_name="estim_Nunavut", index=False)
    print(f"\n  ✔ Tableau Excel sauvegardé : {_xl_robust_path}")
except Exception as _e:
    print(f"  ⚠ Export Excel échoué : {_e}")

# ─────────────────────────────────────────────────────────────────────────────
# 6 bis. Table Stargazer — Coefficients comparés des deux calibrations
#        Refit en statsmodels OLS pour récupérer std. errors, t-stats, p-values.
#        Les coefficients sont identiques à ceux de sklearn (mêmes données).
# ─────────────────────────────────────────────────────────────────────────────
# (i) Données partagées
_y_calib = DATA_2013["Log_VIIRS_SUM_RESAMPL"].astype(float)

# (ii) Modèle 1 — AVEC coordonnées (Log_DMSP + Longitude + Latitude)
_X_avec = sm.add_constant(
    DATA_2013[["Log_DMSP_SUM", "Longitude", "Latitude"]].astype(float),
    has_constant="add",
)
MODEL_CALIB_AVEC = sm.OLS(_y_calib, _X_avec).fit()

# (iii) Modèle 2 — SANS coordonnées (Log_DMSP seul)
_X_sans = sm.add_constant(
    DATA_2013[["Log_DMSP_SUM"]].astype(float),
    has_constant="add",
)
MODEL_CALIB_SANS = sm.OLS(_y_calib, _X_sans).fit()

# (iv) Construction Stargazer
stargazer_calib = Stargazer([MODEL_CALIB_AVEC, MODEL_CALIB_SANS])
stargazer_calib.title(
    "Calibration DMSP $\\rightarrow$ VIIRS --- comparaison avec et sans "
    "coordonnées géographiques (régressions MCO, données 2013)"
)
stargazer_calib.custom_columns(
    ["Avec coordonnées", "Sans coordonnées"], [1, 1]
)
stargazer_calib.rename_covariates({
    "const":         "Constante",
    "Log_DMSP_SUM":  "ln(DMSP)",
    "Longitude":     "Longitude",
    "Latitude":      "Latitude",
})
stargazer_calib.dependent_variable_name("ln(VIIRS rééchantillonné)")
stargazer_calib.covariate_order([
    "const", "Log_DMSP_SUM", "Longitude", "Latitude",
])
stargazer_calib.show_model_numbers(True)
stargazer_calib.significant_digits(4)
stargazer_calib.add_custom_notes([
    "Erreurs-types classiques entre parenthèses.",
    "Longitude et latitude : coordonnées projetées (Mollweide, en mètres) du centroïde "
    "de chaque province ou territoire (éq.~\\eqref{eq:conversion}).",
])

# (v) Export HTML
_path_star_html = os.path.join(
    tab_dir, "stargazer_calibration_avec_vs_sans_coords.html"
)
try:
    with open(_path_star_html, "w", encoding="utf-8") as _f:
        _f.write(stargazer_calib.render_html())
    print(f"  ✔ Stargazer HTML exporté : {_path_star_html}")
except Exception as _e:
    print(f"  ⚠ Export HTML stargazer échoué : {_e}")

# (vi) Export LaTeX (avec \footnotesize et label injectés)
_path_star_tex = os.path.join(
    tab_dir, "stargazer_calibration_avec_vs_sans_coords.tex"
)
try:
    _latex_calib = stargazer_calib.render_latex()
    _latex_calib = _notes_stargazer_sous_tableau(_latex_calib)
    # Coefficients de longitude et de latitude : significant_digits(4) les
    # affiche « 0.0000 (0.0000) », étoiles comprises. On les écrit en
    # notation scientifique, calculée sur le modèle ; les étoiles de
    # Stargazer sont conservées.
    import re as _re
    def _sci_fr(_x):
        # 1.592e-08 -> 1{,}59\times 10^{-8} (mode mathématique)
        _mant, _exp = f"{_x:.2e}".split("e")
        return _mant.replace(".", "{,}") + "\\times 10^{" + str(int(_exp)) + "}"
    for _v in ["Longitude", "Latitude"]:
        _latex_calib, _n_sci = _re.subn(
            r"(?m)^( " + _v + r" & )[^&$]*\$\^\{(\**)\}\$( & .*)\n& \([^)]*\)( & .*)$",
            lambda _g: (_g.group(1) + "$" + _sci_fr(MODEL_CALIB_AVEC.params[_v])
                        + ("{}^{" + _g.group(2) + "}" if _g.group(2) else "")
                        + "$" + _g.group(3) + "\n& ($"
                        + _sci_fr(MODEL_CALIB_AVEC.bse[_v]) + "$)" + _g.group(4)),
            _latex_calib)
        if _n_sci != 1:
            print(f"  ⚠ {_v} : notation scientifique non appliquée")
    _latex_calib = _franciser_stargazer(_latex_calib)
    _latex_calib = _latex_calib.replace(
        r"\begin{tabular}",
        r"\footnotesize" + "\n" + r"\begin{tabular}",
    )
    _latex_calib = _latex_calib.replace(
        r"\end{table}",
        r"  \label{tab:calibration_avec_vs_sans_coords}" + "\n" + r"\end{table}",
    )
    with open(_path_star_tex, "w", encoding="utf-8") as _f:
        _f.write(_latex_calib)
    print(f"  ✔ Stargazer LaTeX exporté : {_path_star_tex}")
except Exception as _e:
    print(f"  ⚠ Export LaTeX stargazer échoué : {_e}")

# (vii) Affichage console des coefficients pour vérification rapide
print("\n  ----- Coefficients comparés (statsmodels OLS) -----")
print("  Modèle AVEC coordonnées :")
print(MODEL_CALIB_AVEC.summary().tables[1])
print("\n  Modèle SANS coordonnées :")
print(MODEL_CALIB_SANS.summary().tables[1])
print(f"\n  R² ajusté : avec coord. = {MODEL_CALIB_AVEC.rsquared_adj:.4f}  |  "
      f"sans coord. = {MODEL_CALIB_SANS.rsquared_adj:.4f}")
print(f"  AIC       : avec coord. = {MODEL_CALIB_AVEC.aic:,.2f}  |  "
      f"sans coord. = {MODEL_CALIB_SANS.aic:,.2f}")
print(f"  BIC       : avec coord. = {MODEL_CALIB_AVEC.bic:,.2f}  |  "
      f"sans coord. = {MODEL_CALIB_SANS.bic:,.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Figure comparative — Séries VIIRS Nunavut (avec vs sans coordonnées)
# ─────────────────────────────────────────────────────────────────────────────
fig_rc, ax_rc = plt.subplots(figsize=(10, 5.5))

ax_rc.plot(
    _estim_nun_comp["Annee"], _estim_nun_comp["VIIRS_AVEC_COORDS"],
    color="#2C5F8A", linewidth=2.0, marker="o", markersize=5,
    label="Avec coordonnées (Log_DMSP + Lon + Lat)",
)
ax_rc.plot(
    _estim_nun_comp["Annee"], _estim_nun_comp["VIIRS_SANS_COORDS"],
    color="#C0392B", linewidth=2.0, marker="s", markersize=5,
    linestyle="--",
    label="Sans coordonnées (Log_DMSP seul)",
)

ax_rc.set_xlabel("Année", fontsize=11)
ax_rc.set_ylabel(
    r"VIIRS estimé — Nunavut (nW$\cdot$cm$^{-2}\cdot$sr$^{-1}$)", fontsize=11
)
ax_rc.set_title(
    "Robustesse de la calibration DMSP → VIIRS — Nunavut (2000–2011)",
    fontsize=12, fontweight="bold",
)
ax_rc.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
ax_rc.legend(fontsize=10, framealpha=0.92, edgecolor="#CCCCCC")
ax_rc.spines["top"].set_visible(False)
ax_rc.spines["right"].set_visible(False)
ax_rc.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#CCCCCC")
ax_rc.set_axisbelow(True)

plt.tight_layout()
_fp_robust = os.path.join(
    fig_dir, "robustesse_calibration_sans_coords_Nunavut.png"
)
plt.savefig(_fp_robust, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
print(f"  ✔ Figure sauvegardée : {_fp_robust}")

# Figure 3×2 — Comparaison par mine (5 mines ; 6e case masquée)
_mines_rc = ["Mine_Meadowbank", "Mine_Meliadine", "Mine_Hope_Bay", "Mine_Baffinland", "Mine_Goose"]
fig_rcm, axes_rcm = plt.subplots(3, 2, figsize=(13, 11.5))
axes_rcm.flatten()[5].axis('off')   # 6e case vide (5 mines)
for ax_m, _mine in zip(axes_rcm.flatten(), _mines_rc):
    _sub = _estim_mines_comp[_estim_mines_comp["Nom"] == _mine]
    if _sub.empty:
        ax_m.set_visible(False)
        continue
    ax_m.plot(_sub["Annee"], _sub["VIIRS_AVEC_COORDS"],
              color="#2C5F8A", marker="o", lw=1.8, label="Avec coord.")
    ax_m.plot(_sub["Annee"], _sub["VIIRS_SANS_COORDS"],
              color="#C0392B", marker="s", lw=1.8, ls="--", label="Sans coord.")
    ax_m.set_title(_mine.replace("_", " "), fontsize=10, fontweight="bold")
    ax_m.set_xlabel("Année", fontsize=9)
    ax_m.set_ylabel("VIIRS estimé", fontsize=9)
    _ymax_m = float(np.nanmax(np.abs(_sub[["VIIRS_AVEC_COORDS", "VIIRS_SANS_COORDS"]].to_numpy(dtype=float))))
    _dec_m = 0 if _ymax_m >= 10 else (1 if _ymax_m >= 1 else (2 if _ymax_m >= 0.1 else 3))
    ax_m.yaxis.set_major_locator(mticker.MaxNLocator(steps=[1, 2, 5, 10]))
    ax_m.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _, d=_dec_m: _fr(v, d)))
    ax_m.legend(fontsize=8, framealpha=0.9)
    ax_m.spines["top"].set_visible(False)
    ax_m.spines["right"].set_visible(False)
    ax_m.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#CCCCCC")
    ax_m.set_axisbelow(True)
plt.tight_layout()
_fp_robust_mines = os.path.join(
    fig_dir, "robustesse_calibration_sans_coords_mines.png"
)
plt.savefig(_fp_robust_mines, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
print(f"  ✔ Figure mines sauvegardée : {_fp_robust_mines}")

print("\n  ✔ Test de robustesse (sans coordonnées) terminé.")
print("=" * 78 + "\n")


#%% GRAPHIQUES — VALIDATION DE LA CONVERSION DMSP → VIIRS
################################################################################
# GRAPHIQUES — VALIDATION DE LA CONVERSION DMSP → VIIRS
#
#  G1 : Nuage de points Log(DMSP) ~ Log(VIIRS) — données 2013, train vs test
#  G2 : VIIRS observé vs VIIRS prédit (échelle originale) — courbe 45°
#  G3 : Série temporelle Nunavut — DMSP→VIIRS estimé (2000–2011)
#                                  + VIIRS observé (2012–2024)
#  G4 : Série temporelle par mine (3 × 2 sous-graphiques, 5 mines)
################################################################################

plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        12,                    # ↑ 10 → 12
    'axes.titlesize':   13,                    # ↑ 11 → 13
    'axes.labelsize':   12,                    # ↑ 10 → 12
    'xtick.labelsize':  11,                    # ↑ 9  → 11
    'ytick.labelsize':  11,                    # ↑ 9  → 11
    'axes.linewidth':   0.8,
    'axes.edgecolor':   '#333333',
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'grid.color':       '#CCCCCC',
    'grid.linewidth':   0.6,
})

_C_TRAIN = '#2C5F8A'   # bleu acier  — entraînement
_C_TEST  = '#C0392B'   # rouge brique — test
_C_DMSP  = '#8A4A2C'   # brun rouille — DMSP estimé
_C_VIIRS = '#2C7A4B'   # vert sauge  — VIIRS observé
_C_FIT   = '#222222'   # gris foncé  — droite ajustée

# ─────────────────────────────────────────────────────────────────────────────
# G1 : Nuage de points Log(DMSP) ~ Log(VIIRS) — entraînement vs test
# ─────────────────────────────────────────────────────────────────────────────
_idx_train = X_train.index
_idx_test  = X_test.index

# Droite ajustée : varier Log_DMSP sur toute la plage, coordonnées moyennes
_x_range_g1 = np.linspace(
    DATA_2013["Log_DMSP_SUM"].min(),
    DATA_2013["Log_DMSP_SUM"].max(), 200
)
_X_fit_df = pd.DataFrame({
    "Log_DMSP_SUM": _x_range_g1,
    "Longitude": np.full(200, DATA_2013["Longitude"].mean()),
    "Latitude": np.full(200, DATA_2013["Latitude"].mean()),
})
_y_fit_g1 = model.predict(_X_fit_df).flatten()

fig_g1, ax_g1 = plt.subplots(figsize=(7.5, 6))

ax_g1.scatter(
    DATA_2013.loc[_idx_train, "Log_DMSP_SUM"],
    DATA_2013.loc[_idx_train, "Log_VIIRS_SUM_RESAMPL"],
    color=_C_TRAIN, alpha=0.70, s=32, zorder=3,
    label=f"Entraînement (n = {len(_idx_train)})"
)
ax_g1.scatter(
    DATA_2013.loc[_idx_test, "Log_DMSP_SUM"],
    DATA_2013.loc[_idx_test, "Log_VIIRS_SUM_RESAMPL"],
    color=_C_TEST, alpha=0.85, s=45, marker='^', zorder=4,
    label=f"Test (n = {len(_idx_test)})"
)
ax_g1.plot(
    _x_range_g1, _y_fit_g1,
    color=_C_FIT, linewidth=1.7, linestyle='-', zorder=2,
    label='Droite ajustée'
)

_annot_g1 = (
    f"$R^2$ entraîn. = {_fr(train_score, 4)}\n"
    f"$R^2$ test      = {_fr(test_score, 4)}\n"
    f"$R^2$ CV moy.  = {_fr(cv_scores.mean(), 4)}"
)
ax_g1.text(
    0.04, 0.97, _annot_g1,
    transform=ax_g1.transAxes, va='top', fontsize=10,    # ↑ 8.5 → 10
    fontfamily='serif',
    bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
              edgecolor='#CCCCCC', linewidth=0.8, alpha=0.92)
)

ax_g1.set_xlabel("Log(DMSP — Digital Number)", fontsize=12)      # ↑ explicite
ax_g1.set_ylabel(r"Log(VIIRS — nW$\cdot$cm$^{-2}\cdot$sr$^{-1}$, rééchantillonné)",
                 fontsize=12)                                      # ↑ explicite
#ax_g1.set_title(
#    "Relation Log(DMSP) ~ Log(VIIRS) — données 2013\n"
#    "Modèle de conversion : régression linéaire (Log_DMSP, X, Y)",
#    fontsize=13, fontweight='bold', pad=8, fontfamily='serif'      # ↑ 11 → 13
#)
ax_g1.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC')   # ↑ 9 → 10
ax_g1.spines['top'].set_visible(False)
ax_g1.spines['right'].set_visible(False)
ax_g1.yaxis.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC', zorder=0)
ax_g1.xaxis.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC', zorder=0)
ax_g1.set_axisbelow(True)

plt.tight_layout()
_fp_g1 = os.path.join(fig_dir, "conversion_DMSP_VIIRS_scatter_log.png")
plt.savefig(_fp_g1, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ G1 sauvegardé : {_fp_g1}")
# ─────────────────────────────────────────────────────────────────────────────
# G2 : VIIRS observé vs VIIRS prédit (échelle originale) — droite 1:1
# ─────────────────────────────────────────────────────────────────────────────
_y_obs_g2  = DATA_2013["VIIRS_SUM_RESAMPL"].values.astype(float)
_y_pred_g2 = predictions.flatten()

_rmse_g2 = np.sqrt(np.mean((_y_obs_g2 - _y_pred_g2) ** 2))
_ss_res   = np.sum((_y_obs_g2 - _y_pred_g2) ** 2)
_ss_tot   = np.sum((_y_obs_g2 - _y_obs_g2.mean()) ** 2)
_r2_g2    = 1 - _ss_res / _ss_tot if _ss_tot > 0 else np.nan

_bisect_g2 = np.linspace(
    min(_y_obs_g2.min(), _y_pred_g2.min()),
    max(_y_obs_g2.max(), _y_pred_g2.max()), 200
)

fig_g2, ax_g2 = plt.subplots(figsize=(6.5, 6))

ax_g2.scatter(
    _y_obs_g2, _y_pred_g2,
    color=_C_TRAIN, alpha=0.70, s=32, zorder=3,
    label='Régions canadiennes (2013)'
)
ax_g2.plot(
    _bisect_g2, _bisect_g2,
    color='#555555', linewidth=1.5, linestyle='--', zorder=2,
    label='Droite 1:1 (prédiction parfaite)'
)

_annot_g2 = f"$R^2$ = {_fr(_r2_g2, 4)}\nRMSE = {_fr(_rmse_g2, 2)}"
ax_g2.text(
    0.04, 0.97, _annot_g2,
    transform=ax_g2.transAxes, va='top', fontsize=10,           # ↑ 11 → 10 (cohérent avec G1)
    fontfamily='serif',
    bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
              edgecolor='#CCCCCC', linewidth=0.8, alpha=0.92)
)

ax_g2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
ax_g2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
ax_g2.set_xlabel(r"VIIRS observé (nW$\cdot$cm$^{-2}\cdot$sr$^{-1}$)", fontsize=12)   # ↑ 10 → 12
ax_g2.set_ylabel(
    r"VIIRS prédit par conversion DMSP (nW$\cdot$cm$^{-2}\cdot$sr$^{-1}$)",
    fontsize=12                                                                        # ↑ 10 → 12
)
#ax_g2.set_title(
#    "Valeurs observées vs valeurs prédites — VIIRS 2013\n"
#    "Validation du modèle de conversion DMSP → VIIRS",
#    fontsize=13, fontweight='bold', pad=8, fontfamily='serif'                          # ↑ 11 → 13
#)
ax_g2.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC')                        # ↑ 11 → 10
ax_g2.spines['top'].set_visible(False)
ax_g2.spines['right'].set_visible(False)
ax_g2.yaxis.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC', zorder=0)
ax_g2.xaxis.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC', zorder=0)
ax_g2.set_axisbelow(True)

plt.tight_layout()
_fp_g2 = os.path.join(fig_dir, "conversion_DMSP_VIIRS_obs_vs_pred.png")
plt.savefig(_fp_g2, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ G2 sauvegardé : {_fp_g2}")
# ─────────────────────────────────────────────────────────────────────────────
# G3 : Série temporelle Nunavut — DMSP→VIIRS estimé (2000–2011)
#                                 + VIIRS observé (2012–2024)
# ─────────────────────────────────────────────────────────────────────────────
_dmsp_nun = (
    DMSP_NUNAVUT_2000_2011[['Annee', 'VIIRS_SUM_RESAMPL']]
    .dropna(subset=['VIIRS_SUM_RESAMPL'])
    .sort_values('Annee')
    .reset_index(drop=True)
)
_viirs_nun = (
    VIIRS_NUNAVUT_RESAMPL[['Annee', 'VIIRS_SUM_RESAMPL']]
    .dropna(subset=['VIIRS_SUM_RESAMPL'])
    .sort_values('Annee')
    .reset_index(drop=True)
)

fig_g3, ax_g3 = plt.subplots(figsize=(13, 5.5))

ax_g3.plot(
    _dmsp_nun['Annee'], _dmsp_nun['VIIRS_SUM_RESAMPL'],
    color=_C_DMSP, linewidth=2.0,
    marker='s', markersize=5.5, markeredgecolor='white', markeredgewidth=0.5,
    linestyle='--', zorder=3,
    label='VIIRS estimé depuis DMSP (2000–2011)'
)
ax_g3.fill_between(
    _dmsp_nun['Annee'], _dmsp_nun['VIIRS_SUM_RESAMPL'],
    alpha=0.10, color=_C_DMSP
)

ax_g3.plot(
    _viirs_nun['Annee'], _viirs_nun['VIIRS_SUM_RESAMPL'],
    color=_C_VIIRS, linewidth=2.0,
    marker='o', markersize=5.5, markeredgecolor='white', markeredgewidth=0.5,
    linestyle='-', zorder=3,
    label='VIIRS observé (2012–2024)'
)
ax_g3.fill_between(
    _viirs_nun['Annee'], _viirs_nun['VIIRS_SUM_RESAMPL'],
    alpha=0.10, color=_C_VIIRS
)

# Zone de chevauchement DMSP / VIIRS (2012–2013)
ax_g3.axvspan(2011.55, 2013.45, alpha=0.07, color='#888888', zorder=1)
_y_max_g3 = max(
    _dmsp_nun['VIIRS_SUM_RESAMPL'].max() if not _dmsp_nun.empty else 0,
    _viirs_nun['VIIRS_SUM_RESAMPL'].max() if not _viirs_nun.empty else 0,
)
ax_g3.text(
    2012.5, _y_max_g3 * 0.97,
    'Chevauchement\nDMSP–VIIRS',
    ha='center', va='top', fontsize=10, fontstyle='italic',                # ↑ inchangé (11→10)
    color='#555555', fontfamily='serif'
)

_all_ann_g3 = sorted(
    set(_dmsp_nun['Annee'].astype(int).tolist()) |
    set(_viirs_nun['Annee'].astype(int).tolist())
)
ax_g3.set_xticks(_all_ann_g3)
ax_g3.set_xticklabels([str(a) for a in _all_ann_g3], rotation=50, ha='right')
ax_g3.set_xlim(_all_ann_g3[0] - 0.6, _all_ann_g3[-1] + 0.6)
ax_g3.set_ylim(bottom=0)

ax_g3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
ax_g3.set_xlabel('Année', fontsize=12, labelpad=5)                        # ↑ 10 → 12
ax_g3.set_ylabel(
    r'Luminosité VIIRS rééchantillonnée (nW$\cdot$cm$^{-2}\cdot$sr$^{-1}$)',
    fontsize=12, labelpad=5                                                # ↑ 10 → 12
)
#ax_g3.set_title(
#    "Série temporelle de luminosité nocturne — Nunavut (2000–2024)\n"
#    "DMSP converti en VIIRS (2000–2011) et VIIRS observé (2012–2024)",
#    fontsize=13, fontweight='bold', pad=8, fontfamily='serif'              # ↑ 11 → 13
#)
ax_g3.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC')           # ↑ 11 → 10
ax_g3.spines['top'].set_visible(False)
ax_g3.spines['right'].set_visible(False)
ax_g3.yaxis.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC', zorder=0)
ax_g3.set_axisbelow(True)

plt.tight_layout()
_fp_g3 = os.path.join(fig_dir, "conversion_serie_temporelle_Nunavut.png")
plt.savefig(_fp_g3, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ G3 sauvegardé : {_fp_g3}")
# ─────────────────────────────────────────────────────────────────────────────
# G4 : Série temporelle par mine (3 × 2 sous-graphiques, 5 mines)
# ─────────────────────────────────────────────────────────────────────────────
_mines_g4 = {
    'Mine_Meadowbank': 'Mine Meadowbank (or, Agnico Eagle)',
    'Mine_Meliadine':  'Mine Meliadine (or, Agnico Eagle)',
    'Mine_Hope_Bay':   'Mine Hope Bay (or, TMAC Resources)',
    'Mine_Baffinland': 'Mine Mary River — Baffinland (fer)',
    'Mine_Goose':      'Mine Goose — Back River (or, B2Gold)',
}

fig_g4, axes_g4 = plt.subplots(3, 2, figsize=(14, 12.5))
axes_g4.flatten()[5].axis('off')   # 6e case vide (5 mines)
#fig_g4.suptitle(
#    "Série temporelle de luminosité nocturne par mine (2000–2024)\n"
#    "DMSP converti en VIIRS (pointillés) et VIIRS observé (trait continu)",
#    fontsize=13, fontweight='bold', y=1.01, fontfamily='serif'           # ↑ 11 → 13
#)

for ax_m, (mine_nom, mine_label) in zip(axes_g4.flatten(), _mines_g4.items()):

    _d_m = (
        DMSP_NUNAVUT_MINE_2000_2011[DMSP_NUNAVUT_MINE_2000_2011["Nom"] == mine_nom]
        [['Annee', 'VIIRS_SUM_RESAMPL']]
        .dropna(subset=['VIIRS_SUM_RESAMPL'])
        .sort_values('Annee')
        .reset_index(drop=True)
    )
    _v_m = (
        VIIRS_NUNAVUT_MINE_RESAMPL[VIIRS_NUNAVUT_MINE_RESAMPL["Nom"] == mine_nom]
        [['Annee', 'VIIRS_SUM_RESAMPL']]
        .dropna(subset=['VIIRS_SUM_RESAMPL'])
        .sort_values('Annee')
        .reset_index(drop=True)
    )

    if not _d_m.empty:
        ax_m.plot(
            _d_m['Annee'], _d_m['VIIRS_SUM_RESAMPL'],
            color=_C_DMSP, linewidth=1.8,
            marker='s', markersize=4.5,
            markeredgecolor='white', markeredgewidth=0.5,
            linestyle='--', zorder=3,
            label='VIIRS estimé (DMSP)'
        )
        ax_m.fill_between(
            _d_m['Annee'], _d_m['VIIRS_SUM_RESAMPL'],
            alpha=0.12, color=_C_DMSP
        )

    if not _v_m.empty:
        ax_m.plot(
            _v_m['Annee'], _v_m['VIIRS_SUM_RESAMPL'],
            color=_C_VIIRS, linewidth=1.8,
            marker='o', markersize=4.5,
            markeredgecolor='white', markeredgewidth=0.5,
            linestyle='-', zorder=3,
            label='VIIRS observé'
        )
        ax_m.fill_between(
            _v_m['Annee'], _v_m['VIIRS_SUM_RESAMPL'],
            alpha=0.12, color=_C_VIIRS
        )

    # Zone chevauchement
    ax_m.axvspan(2011.55, 2013.45, alpha=0.07, color='#888888', zorder=1)

    # Ticks X adaptés
    _ann_m = sorted(
        set(_d_m['Annee'].astype(int).tolist() if not _d_m.empty else []) |
        set(_v_m['Annee'].astype(int).tolist() if not _v_m.empty else [])
    )
    if _ann_m:
        ax_m.set_xticks(_ann_m)
        ax_m.set_xticklabels(
            [str(a) for a in _ann_m], rotation=55, ha='right', fontsize=8   # ↑ 7.5 → 8
        )
        ax_m.set_xlim(_ann_m[0] - 0.6, _ann_m[-1] + 0.6)

    ax_m.set_ylim(bottom=0)
    ax_m.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: _fr(v))
    )
    ax_m.set_title(mine_label, fontsize=10, fontweight='bold',               # ↑ 9.5 → 10
                   pad=5, fontfamily='serif')
    ax_m.set_xlabel('Année', fontsize=9)                                     # ↑ 8.5 → 9
    ax_m.set_ylabel(r'VIIRS (nW$\cdot$cm$^{-2}\cdot$sr$^{-1}$)', fontsize=9) # ↑ 8.5 → 9
    ax_m.legend(fontsize=8, framealpha=0.9, edgecolor='#CCCCCC',             # ↑ 7.5 → 8
                borderpad=0.5, loc='upper left')
    ax_m.spines['top'].set_visible(False)
    ax_m.spines['right'].set_visible(False)
    ax_m.yaxis.grid(True, linestyle=':', linewidth=0.5,
                    color='#CCCCCC', zorder=0)
    ax_m.set_axisbelow(True)

plt.tight_layout()
_fp_g4 = os.path.join(fig_dir, "conversion_serie_temporelle_mines.png")
plt.savefig(_fp_g4, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ G4 sauvegardé : {_fp_g4}")

plt.rcdefaults()
print("\n  ✔ Tous les graphiques de validation DMSP → VIIRS générés.")
####################### MERGE DN A DONNEE NUNAVUT

DN_DONNEES_NUNAVUT_2000_2024 = pd.merge(
    DMSP_VIIRS_2000_2024_NUNAVUT,
    DONNEES_NUNAVUT,   # toutes les colonnes
    on="Annee",
    how="left"
)

################ AJOUT SOMME ANNUELLE DN MINES (pour correction VAEMP et SAMP)
DN_DONNEES_NUNAVUT_2000_2024 = DN_DONNEES_NUNAVUT_2000_2024.merge(
    DN_SUM_MINE_ANNUEL[["Annee", "VIIRS_SUM_MINE_ANNUEL",
                        "Log_VIIRS_SUM_MINE_ANNUEL",
                        "Diff_Log_VIIRS_SUM_MINE_ANNUEL"]],
    on="Annee", how="left"
)

###################   SELECTION DONNEES DE 2005 A 2024
DN_DONNEES_NUNAVUT_2005_2024 = DN_DONNEES_NUNAVUT_2000_2024[(DN_DONNEES_NUNAVUT_2000_2024["Annee"] >= 2005) & (DN_DONNEES_NUNAVUT_2000_2024["Annee"] <= 2024)]
# ─────────────────────────────────────────────────────────────────────────────
# G5 : Série temporelle par mine (3 × 2 sous-graphiques, 5 mines) — VERSION AMÉLIORÉE
# ─────────────────────────────────────────────────────────────────────────────

COULEURS = {
    'Mine_Meadowbank' : '#1b7837',
    'Mine_Baffinland' : '#2166ac',
    'Mine_Hope_Bay'   : '#d6604d',
    'Mine_Meliadine'  : '#762a83',
    'Mine_Goose'      : '#B8860B',
}


mine_open_yr = {
    'Mine_Meadowbank': 2010,
    'Mine_Hope_Bay':   2017,
    'Mine_Baffinland': 2014,
    'Mine_Meliadine':  2019,
    'Mine_Goose':      2025,   # production 2025 (construction 2021-2024) — hors fenêtre 2000-2024
}

fig_g4, axes_g4 = plt.subplots(3, 2, figsize=(14, 13), facecolor='white')
axes_g4.flatten()[5].axis('off')   # 6e case vide (5 mines)
#fig_g4.suptitle(
#    "Série temporelle de luminosité nocturne par mine (2000–2024)\n"
#    "DMSP converti en VIIRS (trait plein) et VIIRS observé (tirets)",
#    fontsize=13, fontweight='bold', y=1.02, fontfamily='serif'           # ↑ 12 → 13
#)

for ax_m, (mine_nom, mine_label) in zip(axes_g4.flatten(), _mines_g4.items()):

    c = COULEURS[mine_nom]   # ← couleur spécifique à la mine (comme Fig. 5)

    _d_m = (
        DMSP_NUNAVUT_MINE_2000_2011[DMSP_NUNAVUT_MINE_2000_2011["Nom"] == mine_nom]
        [['Annee', 'VIIRS_SUM_RESAMPL']]
        .dropna(subset=['VIIRS_SUM_RESAMPL'])
        .sort_values('Annee')
        .reset_index(drop=True)
    )
    _v_m = (
        VIIRS_NUNAVUT_MINE_RESAMPL[VIIRS_NUNAVUT_MINE_RESAMPL["Nom"] == mine_nom]
        [['Annee', 'VIIRS_SUM_RESAMPL']]
        .dropna(subset=['VIIRS_SUM_RESAMPL'])
        .sort_values('Annee')
        .reset_index(drop=True)
    )

    # Calcul ymax pour positionner les annotations
    ymax_d = _d_m['VIIRS_SUM_RESAMPL'].max() if not _d_m.empty else 0
    ymax_v = _v_m['VIIRS_SUM_RESAMPL'].max() if not _v_m.empty else 0
    ymax   = max(ymax_d, ymax_v) * 1.18 if max(ymax_d, ymax_v) > 0 else 1

    # ── DMSP converti (trait plein, cercles) ──────────────────────────────
    if not _d_m.empty:
        ax_m.fill_between(
            _d_m['Annee'], _d_m['VIIRS_SUM_RESAMPL'],
            alpha=0.20, color=c, zorder=2
        )
        ax_m.plot(
            _d_m['Annee'], _d_m['VIIRS_SUM_RESAMPL'],
            color=c, linewidth=2.0,
            marker='o', markersize=5,
            markeredgecolor='white', markeredgewidth=0.6,
            linestyle='-', zorder=4,
            label='VIIRS estimé (DMSP)'
        )

    # ── VIIRS observé (tirets, carrés) ───────────────────────────────────
    if not _v_m.empty:
        ax_m.fill_between(
            _v_m['Annee'], _v_m['VIIRS_SUM_RESAMPL'],
            alpha=0.14, color=c, zorder=2
        )
        ax_m.plot(
            _v_m['Annee'], _v_m['VIIRS_SUM_RESAMPL'],
            color=c, linewidth=2.2,
            marker='s', markersize=5,
            markeredgecolor='white', markeredgewidth=0.6,
            linestyle='--', zorder=4,
            label='VIIRS observé'
        )

    # ── Rupture DMSP → VIIRS ─────────────────────────────────────────────
    ax_m.axvline(2011.5, color='#777777', lw=0.9, ls=':', alpha=0.9, zorder=3)
    ax_m.text(2011.8, ymax * 0.96,
              'DMSP→VIIRS', fontsize=8, color='#666666',               # ↑ 7.5 → 8
              va='top', ha='left', style='italic')

    # ── Ouverture de la mine ──────────────────────────────────────────────
    open_yr = mine_open_yr.get(mine_nom)
    _last_yr_m = max(
        _d_m['Annee'].max() if not _d_m.empty else -np.inf,
        _v_m['Annee'].max() if not _v_m.empty else -np.inf,
    )
    if open_yr and open_yr <= _last_yr_m:   # Goose (2025) hors fenêtre → pas d'annotation
        ax_m.axvline(open_yr, color=c, lw=1.4, ls='-.', alpha=0.80, zorder=3)
        ax_m.text(open_yr + 0.15, ymax * 0.85,
                  f'Ouv. {open_yr}', fontsize=8.5,                      # ↑ 8 → 8.5
                  color=c, fontweight='bold', va='top', ha='left')

    # ── Axes & mise en forme ──────────────────────────────────────────────
    _ann_m = sorted(
        set(_d_m['Annee'].astype(int).tolist() if not _d_m.empty else []) |
        set(_v_m['Annee'].astype(int).tolist() if not _v_m.empty else [])
    )
    if _ann_m:
        ax_m.xaxis.set_major_locator(mticker.MultipleLocator(4))
        ax_m.set_xlim(_ann_m[0] - 0.6, _ann_m[-1] + 0.6)
        ax_m.tick_params(axis='x', labelsize=9.5)                      # ↑ 9 → 9.5

    ax_m.set_ylim(bottom=0, top=ymax)
    ax_m.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: _fr(v))
    )
    ax_m.set_title(mine_label, fontsize=11, fontweight='bold',          # ↑ 10.5 → 11
                   color=c, pad=6, fontfamily='serif')
    ax_m.set_xlabel('Année', fontsize=10)                               # ↑ 9.5 → 10
    ax_m.set_ylabel(r'Luminosité (unités VIIRS)', fontsize=10)          # ↑ 9.5 → 10
    ax_m.legend(fontsize=9, framealpha=0.90, edgecolor='#CCCCCC',       # ↑ 8.5 → 9
                borderpad=0.6, loc='upper left')
    ax_m.spines['top'].set_visible(False)
    ax_m.spines['right'].set_visible(False)
    ax_m.yaxis.grid(True, linestyle=':', linewidth=0.5,
                    color='#CCCCCC', zorder=0)
    ax_m.set_axisbelow(True)

plt.tight_layout(h_pad=2.5, w_pad=2.5)
_fp_g4 = os.path.join(fig_dir, "conversion_serie_temporelle_mines.png")
plt.savefig(_fp_g4, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ G4 sauvegardé : {_fp_g4}")

#%% ALLOCATION DE LA VALEUR AJOUTÉE AURIFÈRE (VAOA_EN) PAR MINE D'OR
################################################################################
# ALLOCATION DE LA VALEUR AJOUTÉE AURIFÈRE (VAOA_EN) PAR MINE D'OR
# Méthode : partage proportionnel à la production en onces par mine
#
#   VAOA_mine(t) = [prod_mine_oz(t) / prod_totale_or_oz(t)] × VAOA_EN(t)
#
#   — Mine Meadowbank  : GPMB_O   (or, Agnico Eagle, opérationnelle 2010)
#   — Mine Meliadine   : GPM_O    (or, Agnico Eagle, opérationnelle 2019)
#   — Mine Hope Bay    : GPHB_O   (or, TMAC Resources, opérationnelle 2017)
#   ⚠ Mine Baffinland (fer) exclue — VAOA_EN couvre l'or uniquement
#   ⚠ Mine Goose (or, B2Gold) exclue — aucune production avant 2025 (part = 0)
################################################################################

TABLE_VAOA = DONNEES_NUNAVUT[['Annee', 'VAOA_EN', 'PIB_EN','VAF_EN','GPMB_O', 'GPM_O', 'GPHB_O', 'GPNV_O','POR_CA']].copy()
# Note the double brackets - outer brackets for indexing, inner brackets for the list of column names
TABLE_VAOA['Share_MBK'] = (TABLE_VAOA['GPMB_O'] / TABLE_VAOA['GPNV_O'])
TABLE_VAOA['Share_MEL'] = (TABLE_VAOA['GPM_O'] / TABLE_VAOA['GPNV_O'])
TABLE_VAOA['Share_HB'] = (TABLE_VAOA['GPHB_O'] / TABLE_VAOA['GPNV_O'])


# ── VAOA allouée par mine (M$ CAD, dollars enchaînés 2017) ───────────────────
TABLE_VAOA['VAOA_MBK'] = TABLE_VAOA['Share_MBK'] * TABLE_VAOA['VAOA_EN']
TABLE_VAOA['VAOA_MEL'] = TABLE_VAOA['Share_MEL'] * TABLE_VAOA['VAOA_EN']
TABLE_VAOA['VAOA_HB']  = TABLE_VAOA['Share_HB']  * TABLE_VAOA['VAOA_EN']

# ── Part en % de la VAOA totale ──────────────────────────────────────────────
TABLE_VAOA['TX_VAOA_MBK'] = TABLE_VAOA['Share_MBK'] * 100
TABLE_VAOA['TX_VAOA_MEL'] = TABLE_VAOA['Share_MEL'] * 100
TABLE_VAOA['TX_VAOA_HB']  = TABLE_VAOA['Share_HB']  * 100

# ══════════════════════════════════════════════════════════════════════════════
# TABLEAU VAOA — Méthode proportionnelle (valeurs et taux par mine)
# ══════════════════════════════════════════════════════════════════════════════
# Première année publiée du modèle de Statistique Canada : 2009, comme le
# modèle Emploi et l'ensemble (choix de l'auteur, 21 oct. 2026). Avant 2009,
# seul le modèle Luminosité est publié. Avec ANNEE_DEB_PUB_SC > ANNEE_FIN_PUB_HP_SC,
# le bloc de publication 2007-2008 ci-dessous est vide : Jericho n'entre plus
# dans la clé publiée du modèle StatCan.
ANNEE_DEB_PUB_SC = 2009
# Dernière année publiée du modèle de Statistique Canada : celle des DI
# (ANNEE_FIN_DI, plus bas, qu'un assert lie à cette constante).
ANNEE_FIN_PUB_SC = 2023
_tab_vaoa = TABLE_VAOA[
    (TABLE_VAOA['Annee'] >= ANNEE_DEB_PUB_SC) & (TABLE_VAOA['Annee'] <= ANNEE_FIN_PUB_SC)
][['Annee', 'VAOA_EN',
   'VAOA_MBK', 'TX_VAOA_MBK',
   'VAOA_MEL', 'TX_VAOA_MEL',
   'VAOA_HB',  'TX_VAOA_HB']].copy()

_tab_vaoa.rename(columns={
    'Annee':       'Année',
    'VAOA_EN':     'VAOA totale\n(M\\$ CAD)',
    'VAOA_MBK':    'Meadowbank\n(M\\$ CAD)',
    'TX_VAOA_MBK': 'Meadowbank\n(\\%)',
    'VAOA_MEL':    'Meliadine\n(M\\$ CAD)',
    'TX_VAOA_MEL': 'Meliadine\n(\\%)',
    'VAOA_HB':     'Hope Bay\n(M\\$ CAD)',
    'TX_VAOA_HB':  'Hope Bay\n(\\%)',
}, inplace=True)

print("\n===== VAOA_EN allouée par mine — méthode proportionnelle (M$ CAD 2017) =====")
print(_tab_vaoa.to_string(index=False, float_format=lambda x: f'{x:,.2f}'))

# ── Export Excel (feuille 1) ──────────────────────────────────────────────────
_xl_vaoa_path = os.path.join(tab_dir, 'tableau_VAOA_allocation.xlsx')
with pd.ExcelWriter(_xl_vaoa_path, engine='openpyxl') as _writer:
    _tab_vaoa.to_excel(_writer, sheet_name='VAOA_proportionnelle', index=False)
print(f"  ✔ Excel sauvegardé : {_xl_vaoa_path}")

# ── Helper : formatage français des nombres pour LaTeX ──────────────────────
def _fmt_fr(val, decimals=1):
    """Formate un nombre en convention française pour LaTeX :
       virgule décimale protégée {,} + espace fine \\, pour les milliers.
       Retourne '---' pour NaN."""
    if pd.isna(val):
        return "---"
    s = f"{val:,.{decimals}f}"               # ex. "1,898.9"
    s = s.replace(",", "§").replace(".", ",").replace("§", r"\,")
    s = s.replace(",", "{,}")                # protéger toutes les virgules
    s = s.replace(r"\{,}", r"\,")            # restaurer le séparateur milliers
    return s

def _is_pct_col(col_name):
    """Détecte une colonne de pourcentage (en-tête contient '\\%' ou '(%)')."""
    return r"\%" in col_name or "(%)" in col_name

# ── Export LaTeX générique au format « mines × (M$ | %) + Total » ────────────
def _pivot_mines_to_latex(df, mines_def, caption, label, fichier,
                          note='', decimals_m=1, decimals_p=1):
    """Génère un tableau LaTeX au format :
       Année | Mine1 (M$ | %) | Mine2 (M$ | %) | ... | Total (M$ | %)

       df         : DataFrame contenant 'Annee' et les colonnes M$/% requises
       mines_def  : liste de tuples (label, col_M$, col_pct) — le dernier est
                    typiquement ('Total', col_total_M$, col_total_pct)
       decimals_m : décimales pour les colonnes M$
       decimals_p : décimales pour les colonnes %
    """
    n_grp   = len(mines_def)
    col_fmt = 'l' + ('rr' * n_grp)

    lines = []
    lines.append(r'\begin{table}[htbp]')
    lines.append(r'  \centering')
    lines.append(r'  \footnotesize')
    lines.append(r'  \setlength{\tabcolsep}{4pt}')
    lines.append(r'  \caption{' + caption + r'}')
    lines.append(r'  \label{' + label + r'}')
    lines.append(r'  \begin{tabular}{' + col_fmt + r'}')
    lines.append(r'    \hline\hline')

    # En-tête niveau 1 : Année + groupes de mines + Total
    _h1 = [r'\multirow{2}{*}{Année}']
    for (lbl, _, _) in mines_def:
        _h1.append(r'\multicolumn{2}{c}{' + lbl + '}')
    lines.append('    ' + ' & '.join(_h1) + r' \\')

    # cmidrule pour chaque paire (M$ | %)
    _cmid = ''
    for i in range(n_grp):
        c1 = 2 + 2 * i
        c2 = c1 + 1
        _cmid += r'\cmidrule(lr){' + f'{c1}-{c2}' + '}'
    lines.append('    ' + _cmid)

    # En-tête niveau 2 : M$ / %
    _h2 = ['']
    for _ in range(n_grp):
        _h2.append(r'M\$')
        _h2.append(r'\%')
    lines.append('    ' + ' & '.join(_h2) + r' \\')
    lines.append(r'    \hline')

    # Données
    for _, row in df.iterrows():
        cells = [str(int(row['Annee']))]
        for (_, col_m, col_p) in mines_def:
            vm = row.get(col_m, np.nan) if col_m else np.nan
            vp = row.get(col_p, np.nan) if col_p else np.nan
            cells.append(_fmt_fr(vm, decimals_m))
            cells.append(_fmt_fr(vp, decimals_p))
        lines.append('    ' + ' & '.join(cells) + r' \\')

    lines.append(r'    \hline\hline')
    lines.append(r'  \end{tabular}')
    if note:
        lines.append(r'  \begin{minipage}{\linewidth}')
        lines.append(r'    \setstretch{1}\vspace{2pt}\footnotesize ' + note)
        lines.append(r'  \end{minipage}')
    lines.append(r'\end{table}')

    _path = os.path.join(tab_dir, fichier)
    with open(_path, 'w', encoding='utf-8') as _f:
        _f.write('\n'.join(lines))
    print(f"  ✔ LaTeX sauvegardé : {_path}")

# ── Préparation des données VAOA : Total M$ (=VAOA_EN) + Total % (=100 par construction)
_vaoa_for_tex = TABLE_VAOA[
    (TABLE_VAOA['Annee'] >= ANNEE_DEB_PUB_SC) & (TABLE_VAOA['Annee'] <= ANNEE_FIN_PUB_SC)
].copy()
# Années sans mine d'or en production et à VAOA nulle : répartition non définie (« --- ») ;
# la phrase de la note ne s'affiche que si de telles années existent
_ans_vaoa_nul = _vaoa_for_tex.loc[(_vaoa_for_tex['GPNV_O'].fillna(0) <= 0)
                                  & (_vaoa_for_tex['VAOA_EN'].fillna(0) == 0), 'Annee'].astype(int).tolist()
_txt_vaoa_sc_nul = ("« --- » : aucune mine d'or en production ; VAOA nulle, répartition non définie."
                    if _ans_vaoa_nul else "")
_vaoa_for_tex['Total_TX_VAOA'] = (
    _vaoa_for_tex[['TX_VAOA_MBK', 'TX_VAOA_MEL', 'TX_VAOA_HB']]
    .sum(axis=1, min_count=1)
)

_pivot_mines_to_latex(
    _vaoa_for_tex,
    mines_def=[
        ('Meadowbank', 'VAOA_MBK', 'TX_VAOA_MBK'),
        ('Meliadine',  'VAOA_MEL', 'TX_VAOA_MEL'),
        ('Hope Bay',   'VAOA_HB',  'TX_VAOA_HB'),
        ('Total',      'VAOA_EN',  'Total_TX_VAOA'),
    ],
    caption=(r"Modèle Statistique Canada : allocation de la valeur ajoutée aurifère (VAOA) par mine d'or "
             r'--- valeurs en M\$~CAD~2017 et parts en~\%, '
             + f"{int(_vaoa_for_tex['Annee'].min())}--{int(_vaoa_for_tex['Annee'].max())}"),
    label='tab:vaoa_proportionnelle',
    fichier='tableau_VAOA_proportionnelle.tex',
    note=(r"\textit{Note :} \% : part de chaque mine d'or en production dans la VAOA de l'année, "
          r'au prorata de ses onces produites (section~\ref{subsec:allocation_vaoa}). '
          + _txt_vaoa_sc_nul),
    decimals_m=2, decimals_p=1
)


#%% GRAPHIQUE DE LA VALEUR AJOUTEE
# ── Graphique : barres empilées VAOA par mine + ligne VAOA totale ─────────────
plt.rcParams.update({
    'font.family':   'serif',
    'font.serif':    ['Times New Roman', 'DejaVu Serif'],
    'font.size':     12,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'grid.color':       '#CCCCCC',
    'grid.linewidth':   0.6,
})

_C_MBK  = '#2C5F8A'   # bleu acier  — Meadowbank
_C_MEL  = '#2C7A4B'   # vert sauge  — Meliadine
_C_HB   = '#8A4A2C'   # brun rouille — Hope Bay
_C_TOT  = '#222222'   # gris foncé  — VAOA totale
# Filtrer les années avec au moins une mine active
_tv = TABLE_VAOA[TABLE_VAOA['GPNV_O'] > 0].sort_values('Annee').reset_index(drop=True)
_annees_v = _tv['Annee'].astype(int).values
_x_v = np.arange(len(_annees_v))

fig_vaoa, ax_vaoa = plt.subplots(figsize=(13, 6))

# Barres empilées
_b1 = ax_vaoa.bar(
    _x_v, _tv['VAOA_MBK'],
    color=_C_MBK, alpha=0.82, edgecolor='white', linewidth=0.3,
    width=0.65, zorder=2, label='Meadowbank'
)
_b2 = ax_vaoa.bar(
    _x_v, _tv['VAOA_MEL'],
    bottom=_tv['VAOA_MBK'],
    color=_C_MEL, alpha=0.82, edgecolor='white', linewidth=0.3,
    width=0.65, zorder=2, label='Meliadine'
)
_b3 = ax_vaoa.bar(
    _x_v, _tv['VAOA_HB'],
    bottom=_tv['VAOA_MBK'] + _tv['VAOA_MEL'],
    color=_C_HB, alpha=0.82, edgecolor='white', linewidth=0.3,
    width=0.65, zorder=2, label='Hope Bay'
)

# Ligne VAOA totale
ax_vaoa.plot(
    _x_v, _tv['VAOA_EN'],
    color=_C_TOT, linewidth=1.8, linestyle='--',
    marker='D', markersize=4.5, markeredgecolor='white', markeredgewidth=0.5,
    zorder=4, label='VAOA totale (officielle)'
)

# Axes
ax_vaoa.set_xticks(_x_v)
ax_vaoa.set_xticklabels([str(a) for a in _annees_v], rotation=50, ha='right')
ax_vaoa.set_xlim(-0.6, len(_x_v) - 0.4)
ax_vaoa.set_ylim(bottom=0)
ax_vaoa.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda v, _: _fr(v))
)
ax_vaoa.set_xlabel('Année', fontsize=12, labelpad=5)                    # ↑ 10 → 12
ax_vaoa.set_ylabel('Valeur ajoutée aurifère (M$ CAD, base 2017)',
                   fontsize=12, labelpad=5)                             # ↑ 10 → 12
#ax_vaoa.set_title(
#    "Allocation de la valeur ajoutée aurifère (VAOA) par mine d'or — Nunavut\n"
#    "Partage proportionnel à la production en onces",
#    fontsize=13, fontweight='bold', pad=8, fontfamily='serif'           # ↑ 11 → 13
#)
ax_vaoa.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC',       # ↑ 9 → 10
               loc='upper left', borderpad=0.6)
ax_vaoa.spines['top'].set_visible(False)
ax_vaoa.spines['right'].set_visible(False)
ax_vaoa.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
ax_vaoa.set_axisbelow(True)

plt.tight_layout()
_fp_vaoa = os.path.join(fig_dir, "vaoa_allocation_mines_or.png")
plt.savefig(_fp_vaoa, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure VAOA sauvegardée : {_fp_vaoa}")

# ── Graphique 2 : parts (%) en barres empilées ────────────────────────────────
fig_vaoa_pct, ax_pct = plt.subplots(figsize=(13, 5.5))

ax_pct.bar(
    _x_v, _tv['TX_VAOA_MBK'],
    color=_C_MBK, alpha=0.82, edgecolor='white', linewidth=0.3,
    width=0.65, zorder=2, label='Meadowbank'
)
ax_pct.bar(
    _x_v, _tv['TX_VAOA_MEL'],
    bottom=_tv['TX_VAOA_MBK'],
    color=_C_MEL, alpha=0.82, edgecolor='white', linewidth=0.3,
    width=0.65, zorder=2, label='Meliadine'
)
ax_pct.bar(
    _x_v, _tv['TX_VAOA_HB'],
    bottom=_tv['TX_VAOA_MBK'] + _tv['TX_VAOA_MEL'],
    color=_C_HB, alpha=0.82, edgecolor='white', linewidth=0.3,
    width=0.65, zorder=2, label='Hope Bay'
)

ax_pct.axhline(100, color='#555555', linewidth=0.9,
               linestyle=':', zorder=3)

ax_pct.set_xticks(_x_v)
ax_pct.set_xticklabels([str(a) for a in _annees_v], rotation=50, ha='right')
ax_pct.set_xlim(-0.6, len(_x_v) - 0.4)
ax_pct.set_ylim(0, 108)
ax_pct.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda v, _: _fr(v) + ' %')
)
ax_pct.set_xlabel('Année', fontsize=12, labelpad=5)                     # ↑ 10 → 12
ax_pct.set_ylabel('Part de la VAOA aurifère (%)', fontsize=12, labelpad=5)  # ↑ 10 → 12
#ax_pct.set_title(
#    "Part de chaque mine dans la valeur ajoutée aurifère (VAOA) — Nunavut\n"
#    "Basée sur la production en onces d'or",
#    fontsize=13, fontweight='bold', pad=8, fontfamily='serif'           # ↑ 11 → 13
#)
ax_pct.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC',        # ↑ 9 → 10
              loc='upper left', borderpad=0.6)
ax_pct.spines['top'].set_visible(False)
ax_pct.spines['right'].set_visible(False)
ax_pct.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
ax_pct.set_axisbelow(True)

plt.tight_layout()
_fp_vaoa_pct = os.path.join(fig_dir, "vaoa_parts_mines_or.png")
plt.savefig(_fp_vaoa_pct, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure parts VAOA sauvegardée : {_fp_vaoa_pct}")

plt.rcdefaults()
print("\n  ✔ Allocation VAOA par mine terminée.")


#%% ALLOCATION SOUTIENT DES ACTIVITES MINIERES

TABLE_SAM = DONNEES_NUNAVUT[['Annee', 'SAMP_EN','GPMB_CAD_EN','GPM_CAD_EN' ,'GPHB_CAD_EN','IPB_CAD_EN',
                             'PROD_MINE_CAD_EN',"DIMBCA_EN","DIMCA_EN",
                             "DIHBCA_EN","DIBCA_EN","DIBRCA_EN", "DI_MINIER_EN"]].copy()

cols_di = ["DIMBCA_EN", "DIMCA_EN", "DIHBCA_EN", "DIBCA_EN", "DIBRCA_EN"]

# Garde-fou données : en 2024 seule DIBRCA_EN (Goose) est renseignée dans
# DONNEES_NUNAVUT.xlsx ; une allocation sur cette base attribuerait 100 % du
# SAMP à Goose et NaN aux quatre autres mines. Tant que les DI 2024 des
# autres mines ne sont pas saisies, l'année est neutralisée (parts NaN,
# comme 2005-2006 sans DI).
_di_seule_goose = TABLE_SAM[cols_di[:-1]].isna().all(axis=1) & TABLE_SAM["DIBRCA_EN"].notna()
if _di_seule_goose.any():
    print("  ⚠ DI renseignées pour Goose seulement (année(s) neutralisée(s) dans l'allocation SAM) :",
          TABLE_SAM.loc[_di_seule_goose, "Annee"].astype(int).tolist())
    TABLE_SAM.loc[_di_seule_goose, cols_di] = np.nan

# Choix de l'auteur (20 oct. 2026) : les DI postérieures à ANNEE_FIN_DI ne sont
# pas utilisées. Les DI 2024 sont incomplètes (Baffinland non déclarée) : les
# utiliser attribuerait à Mary River une part nulle du SAMP 2024 et ferait
# entrer 2024 dans la validation externe pour une partie des modèles.
ANNEE_FIN_DI = 2023
assert ANNEE_FIN_PUB_SC == ANNEE_FIN_DI, \
    "fenêtre de publication du modèle StatCan différente de ANNEE_FIN_DI"
_di_apres_fin = TABLE_SAM['Annee'] > ANNEE_FIN_DI
_di_ecartees = _di_apres_fin & TABLE_SAM[cols_di].notna().any(axis=1)
if _di_ecartees.any():
    print(f"  ⚠ DI postérieures à {ANNEE_FIN_DI} non utilisées (année(s) non allouée(s) dans l'allocation SAM) :",
          TABLE_SAM.loc[_di_ecartees, "Annee"].astype(int).tolist())
TABLE_SAM.loc[_di_apres_fin, cols_di] = np.nan
TABLE_SAM["DI_TOTAL"] = TABLE_SAM[cols_di].sum(axis=1, min_count=1)

# Filtrer la base
TABLE_DN_MINE_Long = DMSP_VIIRS_MINE_VILLE_2000_2024[['Annee','Nom','VIIRS_SUM_RESAMPL']].copy()

TABLE_DN_MINE_SUM = TABLE_DN_MINE_Long.pivot_table(
    index='Annee',
    columns='Nom',
    values='VIIRS_SUM_RESAMPL',
    aggfunc='mean'
)

MINES5 = ['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay', 'Mine_Baffinland', 'Mine_Goose']
TABLE_DN_MINE_SUM['Total_DN'] = TABLE_DN_MINE_SUM[MINES5].sum(axis=1)

TABLE_DN_SAM = (
    TABLE_DN_MINE_SUM
    .merge(TABLE_SAM, on='Annee', how='inner')
    .merge(TABLE_VAOA, on='Annee', how='inner')
)



# DI d'une mine non déclarée (cellule vide de DONNEES_NUNAVUT.xlsx) alors que
# d'autres mines déclarent la leur la même année : DI_TOTAL ignore la cellule
# vide, donc le SAMP de l'année est réparti entre les seules mines déclarantes
# et la part de la mine non déclarante est NULLE par construction. Elle est
# publiée 0 (et non « --- »), avec une note. Les années sans aucune DI
# (DI_TOTAL NaN : 2005-2006, 2024 neutralisée) restent NaN.
_di_decl = TABLE_DN_SAM['DI_TOTAL'].notna()
_DI_NON_DECL = {}   # libellé de mine -> années à DI non déclarée (part nulle)
for _lbl_di, _col_di in [('Meadowbank', 'DIMBCA_EN'), ('Meliadine', 'DIMCA_EN'),
                         ('Hope Bay', 'DIHBCA_EN'), ('Baffinland', 'DIBCA_EN'),
                         ('Goose', 'DIBRCA_EN')]:
    _DI_NON_DECL[_lbl_di] = (TABLE_DN_SAM.loc[_di_decl & TABLE_DN_SAM[_col_di].isna(),
                                              'Annee'].astype(int).tolist())

def _part_di(_col):
    return TABLE_DN_SAM[_col].fillna(0).where(_di_decl) / TABLE_DN_SAM['DI_TOTAL']

TABLE_DN_SAM['Share_SAM_MBK'] = _part_di('DIMBCA_EN')
TABLE_DN_SAM['Share_SAM_MEL'] = _part_di('DIMCA_EN')
TABLE_DN_SAM['Share_SAM_HB']  = _part_di('DIHBCA_EN')
TABLE_DN_SAM['Share_SAM_BAF'] = _part_di('DIBCA_EN')
TABLE_DN_SAM['Share_SAM_BR']  = _part_di('DIBRCA_EN')


# ── VAOA allouée par mine (M$ CAD, dollars enchaînés 2017) ───────────────────
TABLE_DN_SAM['SAM_MBK'] = TABLE_DN_SAM['Share_SAM_MBK'] * TABLE_DN_SAM['SAMP_EN']
TABLE_DN_SAM['SAM_MEL'] = TABLE_DN_SAM['Share_SAM_MEL'] * TABLE_DN_SAM['SAMP_EN']

TABLE_DN_SAM['SAM_HB'] = TABLE_DN_SAM['Share_SAM_HB'] * TABLE_DN_SAM['SAMP_EN']
TABLE_DN_SAM['SAM_BAF'] = TABLE_DN_SAM['Share_SAM_BAF'] * TABLE_DN_SAM['SAMP_EN']
TABLE_DN_SAM['SAM_BR'] = TABLE_DN_SAM['Share_SAM_BR'] * TABLE_DN_SAM['SAMP_EN']


# ── Part en % de la VAOA totale ──────────────────────────────────────────────
TABLE_DN_SAM['TX_SAM_MBK'] = TABLE_DN_SAM['Share_SAM_MBK'] * 100

TABLE_DN_SAM['TX_SAM_MEL'] = TABLE_DN_SAM['Share_SAM_MEL'] * 100
TABLE_DN_SAM['TX_SAM_HB'] = TABLE_DN_SAM['Share_SAM_HB'] * 100

TABLE_DN_SAM['TX_SAM_BAF'] = TABLE_DN_SAM['Share_SAM_BAF'] * 100
TABLE_DN_SAM['TX_SAM_BR'] = TABLE_DN_SAM['Share_SAM_BR'] * 100


TABLE_DN_SAM['Total_TX'] = TABLE_DN_SAM[
    ['TX_SAM_MBK', 'TX_SAM_MEL', 'TX_SAM_HB', 'TX_SAM_BAF', 'TX_SAM_BR']
].sum(axis=1, min_count=1)


#%% MODÈLE STATISTIQUE CANADA

TABLE_DN_SAM['PIB_MEL_SC'] = TABLE_DN_SAM['SAM_MEL'] + TABLE_DN_SAM['VAOA_MEL'].fillna(0)
TABLE_DN_SAM['PIB_MBK_SC'] = TABLE_DN_SAM['SAM_MBK'] + TABLE_DN_SAM['VAOA_MBK'].fillna(0)
TABLE_DN_SAM['PIB_HB_SC'] = TABLE_DN_SAM['SAM_HB'] + TABLE_DN_SAM['VAOA_HB'].fillna(0)
TABLE_DN_SAM['PIB_BAF_SC'] = TABLE_DN_SAM['SAM_BAF'] + TABLE_DN_SAM['VAF_EN']
TABLE_DN_SAM['PIB_BR_SC'] = TABLE_DN_SAM['SAM_BR']


TABLE_DN_SAM['TX_PIB_MEL_SC'] = (TABLE_DN_SAM['PIB_MEL_SC'] / TABLE_DN_SAM['PIB_EN'])*100
TABLE_DN_SAM['TX_PIB_MBK_SC'] = (TABLE_DN_SAM['PIB_MBK_SC'] / TABLE_DN_SAM['PIB_EN'])*100
TABLE_DN_SAM['TX_PIB_HB_SC'] = (TABLE_DN_SAM['PIB_HB_SC'] / TABLE_DN_SAM['PIB_EN'])*100
TABLE_DN_SAM['TX_PIB_BAF_SC'] = (TABLE_DN_SAM['PIB_BAF_SC'] / TABLE_DN_SAM['PIB_EN'])*100
TABLE_DN_SAM['TX_PIB_BR_SC'] = (TABLE_DN_SAM['PIB_BR_SC'] / TABLE_DN_SAM['PIB_EN'])*100


TABLE_DN_SAM['Total_TX_PIB'] = TABLE_DN_SAM[
    ['TX_PIB_MBK_SC', 'TX_PIB_MEL_SC', 'TX_PIB_HB_SC', 'TX_PIB_BAF_SC', 'TX_PIB_BR_SC']
].sum(axis=1, min_count=1)   # NaN-tolérant : TX_PIB_BR_SC est NaN avant 2013

# ── Restriction du modèle StatCan : démarre en 2009 ─────────────────────────
# Fenêtre commune aux trois modèles d'allocation : 2009 est la première année
# où les trois clés (effectifs, dépenses d'investissement, luminosité) sont
# simultanément disponibles. Avant 2009 la clé DI ne repose que sur une seule
# mine (Meadowbank en 2007-2008) ou sur aucune (2005-2006). Les colonnes _SC
# sont mises à NaN avant 2009 ; les tableaux et figures qui utilisent
# dropna(subset=...) excluront automatiquement ces années.
_sc_mask_pre2009 = TABLE_DN_SAM['Annee'] < 2009
_sc_cols_to_mask = [
    'PIB_MEL_SC', 'PIB_MBK_SC', 'PIB_HB_SC', 'PIB_BAF_SC', 'PIB_BR_SC',
    'TX_PIB_MEL_SC', 'TX_PIB_MBK_SC', 'TX_PIB_HB_SC', 'TX_PIB_BAF_SC', 'TX_PIB_BR_SC',
    'Total_TX_PIB',
]
TABLE_DN_SAM.loc[_sc_mask_pre2009, _sc_cols_to_mask] = np.nan

# ── Publication du modèle de Statistique Canada à partir de 2007 ─────────────
# Les années 2007-2008 ne sont publiées que dans les sorties propres au modèle :
# tableau_SAM_allocation, tableau_pib_mines_StatCan (et leurs exports Excel)
# et figure PIB_mine_StatCan. TABLE_DN_SAM, donc TABLE_COMP, les comparaisons,
# l'ensemble, la validation et la réconciliation, restent bornés à 2009.
# Sur 2007-2008, la mine de diamants Jericho (production 2006-2008), extérieure
# au panel, entre dans la clé DI du SAMP avec ses dépenses déclarées (DIJUS,
# converties en dollars canadiens puis déflatées comme celles des cinq mines) ;
# sa part n'est pas publiée : le total des cinq mines est alors inférieur à A_t.
ANNEE_FIN_PUB_HP_SC = 2008

def _en_annees(_a):
    """« En 2007 », « En 2007 et 2008 », « De 2005 à 2008 » : début de phrase calculé."""
    _a = sorted(int(x) for x in _a)
    if len(_a) == 1:
        return f"En {_a[0]}"
    if _a == list(range(_a[0], _a[-1] + 1)):
        return f"En {_a[0]} et {_a[-1]}" if len(_a) == 2 else f"De {_a[0]} à {_a[-1]}"
    return "En " + ", ".join(map(str, _a[:-1])) + f" et {_a[-1]}"
_dij = DONNEES_NUNAVUT[['Annee']].copy()
_dij['DIJCA_EN'] = (pd.to_numeric(DONNEES_NUNAVUT['DIJUS'], errors='coerce')
                    * DONNEES_NUNAVUT['TAUSCAD'] / DONNEES_NUNAVUT['IPCAJUSTE'])
_sp = (TABLE_DN_SAM[TABLE_DN_SAM['Annee'].between(ANNEE_DEB_PUB_SC, ANNEE_FIN_PUB_HP_SC)]
       .merge(_dij, on='Annee', how='left'))
_cols_di_pub = ['DIMBCA_EN', 'DIMCA_EN', 'DIHBCA_EN', 'DIBCA_EN', 'DIBRCA_EN', 'DIJCA_EN']
_sp_decl = _sp[_cols_di_pub].notna().any(axis=1)
_sp['DI_TOTAL_PUB'] = _sp[_cols_di_pub].sum(axis=1, min_count=1)
_SF_DI_SC = [('MBK', 'DIMBCA_EN'), ('MEL', 'DIMCA_EN'), ('HB', 'DIHBCA_EN'),
             ('BAF', 'DIBCA_EN'), ('BR', 'DIBRCA_EN')]
for _sf, _col in _SF_DI_SC:
    _sh = _sp[_col].fillna(0).where(_sp_decl) / _sp['DI_TOTAL_PUB']
    _sp[f'SAM_{_sf}'] = _sh * _sp['SAMP_EN']
    _sp[f'TX_SAM_{_sf}'] = _sh * 100
_sp['SAM_JER'] = _sp['DIJCA_EN'].fillna(0).where(_sp_decl) / _sp['DI_TOTAL_PUB'] * _sp['SAMP_EN']
_sp['Total_TX'] = _sp[[f'TX_SAM_{_sf}' for _sf, _ in _SF_DI_SC]].sum(axis=1, min_count=1)

# Composition identique à celle du modèle (aucune mine d'or ne produit en 2007-2008)
_sp['PIB_MEL_SC'] = _sp['SAM_MEL'] + _sp['VAOA_MEL'].fillna(0)
_sp['PIB_MBK_SC'] = _sp['SAM_MBK'] + _sp['VAOA_MBK'].fillna(0)
_sp['PIB_HB_SC']  = _sp['SAM_HB']  + _sp['VAOA_HB'].fillna(0)
_sp['PIB_BAF_SC'] = _sp['SAM_BAF'] + _sp['VAF_EN']
_sp['PIB_BR_SC']  = _sp['SAM_BR']
for _sf in ['MEL', 'MBK', 'HB', 'BAF', 'BR']:
    _sp[f'TX_PIB_{_sf}_SC'] = _sp[f'PIB_{_sf}_SC'] / _sp['PIB_EN'] * 100
_sp['Total_TX_PIB'] = _sp[[f'TX_PIB_{_sf}_SC' for _sf in ['MBK', 'MEL', 'HB', 'BAF', 'BR']]].sum(axis=1, min_count=1)

_ANS_JER_SC = _sp.loc[_sp['SAM_JER'].fillna(0) > 0, 'Annee'].astype(int).tolist()
_cols_pub_sc = (['Annee', 'SAMP_EN', 'PIB_EN', 'Total_TX', 'Total_TX_PIB']
                + [f'{p}_{sf}' for sf, _ in _SF_DI_SC for p in ('SAM', 'TX_SAM')]
                + [f'PIB_{sf}_SC' for sf in ['MEL', 'MBK', 'HB', 'BAF', 'BR']]
                + [f'TX_PIB_{sf}_SC' for sf in ['MEL', 'MBK', 'HB', 'BAF', 'BR']])
TABLE_DN_SC_PUB = (pd.concat([_sp[_cols_pub_sc],
                              TABLE_DN_SAM.loc[TABLE_DN_SAM['Annee'] > ANNEE_FIN_PUB_HP_SC, _cols_pub_sc]],
                             ignore_index=True)
                   .sort_values('Annee').reset_index(drop=True))
if len(_sp):
    print(f"\n  Publication Statistique Canada {ANNEE_DEB_PUB_SC}-{ANNEE_FIN_PUB_HP_SC} — part de Jericho dans le SAMP (M$, non publiée) :")
    print(_sp[['Annee', 'DIMBCA_EN', 'DIJCA_EN', 'SAMP_EN', 'SAM_MBK', 'SAM_JER']].round(2).to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# TABLEAU SAM : Allocation du soutien aux activités minières par mine
# ══════════════════════════════════════════════════════════════════════════════

# ── Tableau A : Valeurs et taux par mine ─────────────────────────────────────
_tab_sam = TABLE_DN_SC_PUB[
    (TABLE_DN_SC_PUB['Annee'] >= ANNEE_DEB_PUB_SC) & (TABLE_DN_SC_PUB['Annee'] <= ANNEE_FIN_PUB_SC)
][['Annee', 'SAMP_EN',
   'SAM_MBK', 'TX_SAM_MBK',
   'SAM_MEL', 'TX_SAM_MEL',
   'SAM_HB',  'TX_SAM_HB',
   'SAM_BAF', 'TX_SAM_BAF',
   'SAM_BR',  'TX_SAM_BR',
   'Total_TX']].copy()

_tab_sam.rename(columns={
    'Annee':       'Année',
    'SAMP_EN':     'SAMP total\n(M\\$ CAD)',
    'SAM_MBK':     'Meadowbank\n(M\\$ CAD)',
    'TX_SAM_MBK':  'Meadowbank\n(\\%)',
    'SAM_MEL':     'Meliadine\n(M\\$ CAD)',
    'TX_SAM_MEL':  'Meliadine\n(\\%)',
    'SAM_HB':      'Hope Bay\n(M\\$ CAD)',
    'TX_SAM_HB':   'Hope Bay\n(\\%)',
    'SAM_BAF':     'Baffinland\n(M\\$ CAD)',
    'TX_SAM_BAF':  'Baffinland\n(\\%)',
    'SAM_BR':      'Goose\n(M\\$ CAD)',
    'TX_SAM_BR':   'Goose\n(\\%)',
    'Total_TX':    'Total\n(\\%)',
}, inplace=True)

print("\n===== Allocation SAM par mine (valeurs M$ CAD 2017 et taux %) =====")
print(_tab_sam.to_string(index=False, float_format=lambda x: f'{x:,.2f}'))

# ── Export Excel ──────────────────────────────────────────────────────────────
_xl_sam_path = os.path.join(tab_dir, 'tableau_SAM_allocation.xlsx')
with pd.ExcelWriter(_xl_sam_path, engine='openpyxl') as _writer:
    _tab_sam.to_excel(_writer, sheet_name='SAM_allocation', index=False)
print(f"  ✔ Excel sauvegardé : {_xl_sam_path}")

# ── Export LaTeX SAMP (même format que VAOA : mines × M$|% + Total) ──────────
_sam_for_tex = TABLE_DN_SC_PUB[
    (TABLE_DN_SC_PUB['Annee'] >= ANNEE_DEB_PUB_SC) & (TABLE_DN_SC_PUB['Annee'] <= ANNEE_FIN_PUB_SC)
].copy()
# Total M$ = somme des SAM des 5 mines (= SAMP_EN par construction : les 5 parts
# DI somment à 100 % dès qu'au moins une mine déclare une dépense d'investissement).
# min_count=1 : les années sans aucune DI (2005-2006, 2024 neutralisée) affichent
# « --- » comme les cellules par mine, et non un faux « 0,00 ».
_sam_for_tex['Total_SAM'] = (
    _sam_for_tex[['SAM_MBK', 'SAM_MEL', 'SAM_HB', 'SAM_BAF', 'SAM_BR']]
    .sum(axis=1, min_count=1)
)

# Note des cellules nulles par construction (DI non déclarée, voir
# _DI_NON_DECL dans la section d'allocation du SAMP). Texte calculé, aucune
# année en dur.
def _plages_annees(_ans):
    _ans = sorted(int(a) for a in _ans)
    _out, _deb, _prec = [], None, None
    for _a in _ans:
        if _deb is not None and _a == _prec + 1:
            _prec = _a
            continue
        if _deb is not None:
            _out.append(str(_deb) if _deb == _prec else f"{_deb}--{_prec}")
        _deb = _prec = _a
    if _deb is not None:
        _out.append(str(_deb) if _deb == _prec else f"{_deb}--{_prec}")
    return ", ".join(_out)

def _txt_di_non_decl(_annees_table):
    # Texte « Mine (années), … » des parts nulles par DI non déclarée,
    # limité aux années affichées par le tableau
    _ens = set(int(a) for a in _annees_table)
    _parts = []
    for _lbl, _ans in _DI_NON_DECL.items():
        _a = [a for a in _ans if a in _ens]
        if _a:
            _parts.append(f"{_lbl} ({_plages_annees(_a)})")
    return ", ".join(_parts)

_txt_sam_manq = _txt_di_non_decl(_sam_for_tex['Annee'])
_ans_jer_sam = [a for a in _ANS_JER_SC if a in set(_sam_for_tex['Annee'].astype(int))]
_txt_jer_sam = ((_en_annees(_ans_jer_sam) + ", la mine de diamants Jericho, extérieure "
                 "au panel, entre dans la clé avec ses DI déclarées ; sa part n'est pas reportée, "
                 "et la colonne « Total » est alors inférieure à 100~\\%. ") if _ans_jer_sam else "")
# Phrase sur les parts nulles (DI non déclarées), affichée seulement si un tel cas existe
_note_sam_manq = ("Une valeur nulle signale des dépenses d'investissement non déclarées cette année-là. "
                  if _txt_sam_manq else "")

_pivot_mines_to_latex(
    _sam_for_tex,
    mines_def=[
        ('Meadowbank', 'SAM_MBK',   'TX_SAM_MBK'),
        ('Meliadine',  'SAM_MEL',   'TX_SAM_MEL'),
        ('Hope Bay',   'SAM_HB',    'TX_SAM_HB'),
        ('Baffinland', 'SAM_BAF',   'TX_SAM_BAF'),
        ('Goose',      'SAM_BR',    'TX_SAM_BR'),
        ('Total',      'Total_SAM', 'Total_TX'),
    ],
    caption=(r'Modèle Statistique Canada : allocation du soutien aux activités minières (SAMP) par mine '
             r'--- valeurs en M\$~CAD~2017 et parts en~\%, '
             + f"{int(_sam_for_tex['Annee'].min())}--{int(_sam_for_tex['Annee'].max())}"),
    label='tab:sam_allocation',
    fichier='tableau_SAM_allocation.tex',
    note=(r"\textit{Note :} \% : part de chaque mine dans le SAMP de l'année, au prorata de ses "
          r"dépenses d'investissement (section~\ref{subsec:allocation_samp}). "
          + _note_sam_manq + _txt_jer_sam),
    decimals_m=2, decimals_p=1
)
#%% CALCUL PIB CORRIGE
# ============================================================
# PARAMÈTRES
# ============================================================
rho       = 0.94   # Canada = pays développé
alpha     = 0.45   # élasticité lumière-PIB
base_year = 2024

# ============================================================
# RÉGRESSIONS
# ============================================================

# Régression en différences logarithmiques (pour alpha)
Diff_Log_pib          = DN_DONNEES_NUNAVUT_2005_2024["Diff_Log_PIB_EN"]
Diff_Log_viirs        = DN_DONNEES_NUNAVUT_2005_2024["Diff_Log_VIIRS_SUM_RESAMPL"]
Diff_Log_viirs_const  = sm.add_constant(Diff_Log_viirs)
model_diff            = sm.OLS(Diff_Log_pib, Diff_Log_viirs_const).fit(cov_type='HC3')
print(model_diff.summary())

# Régression en niveaux logarithmiques (pour valeur de base 2024)
Log_pib         = DN_DONNEES_NUNAVUT_2005_2024["Log_PIB_EN"]
Log_viirs       = DN_DONNEES_NUNAVUT_2005_2024["Log_VIIRS_SUM_RESAMPL"]
Log_viirs_const = sm.add_constant(Log_viirs)
model_niveaux   = sm.OLS(Log_pib, Log_viirs_const).fit(cov_type='HC3')
print(model_niveaux.summary())

# ============================================================
# TRIER PAR ANNÉE
# ============================================================
DN_DONNEES_NUNAVUT_2005_2024 = (
    DN_DONNEES_NUNAVUT_2005_2024
    .sort_values('Annee', ascending=True)
    .reset_index(drop=True)
)

# ============================================================
# ÉQUATION 2 — Taux de croissance révisé (niveau régional)
# y*_t = rho * y_t + (1-rho) * alpha * Diff_Log_VIIRS_t
# Pas de condition sur DN — équation nationale
# ============================================================
DN_DONNEES_NUNAVUT_2005_2024['g_revisee'] = (
    rho * DN_DONNEES_NUNAVUT_2005_2024['Diff_Log_PIB_EN']
    + (1 - rho) * alpha
    * DN_DONNEES_NUNAVUT_2005_2024['Diff_Log_VIIRS_SUM_RESAMPL']
)

# ============================================================
# VALEUR DE BASE 2024 — même méthode que Modele Chen
# base_pib = PIB_EN[2024] directement (valeur réelle pour l'année de référence)
# ============================================================
DN_DONNEES_NUNAVUT_2005_2024['PIB_REEL'] = np.nan

base_pib = DN_DONNEES_NUNAVUT_2005_2024.loc[
    DN_DONNEES_NUNAVUT_2005_2024['Annee'] == base_year, 'PIB_EN'
].values[0]

DN_DONNEES_NUNAVUT_2005_2024.loc[
    DN_DONNEES_NUNAVUT_2005_2024['Annee'] == base_year, 'PIB_REEL'
] = base_pib

print(f"\nPIB de base {base_year} : {base_pib:,.0f}")

# ============================================================
# ÉQUATION 21 — Calcul rétrospectif (même forme que l'éq. 3.27, Chen)
# PIB_t = PIB_{t+1} * exp(-g_{t+1})   si VIIRS_t != 0
# PIB_t = 0                           si VIIRS_t == 0
# g_revisee est un taux LOGARITHMIQUE en différence arrière (croissance
# t-1 -> t, indexé en t) : le facteur reliant t à t+1 est donc daté t+1,
# et l'inverse exact est exp(-g), non 1/(1+g).
# ============================================================
for i in range(len(DN_DONNEES_NUNAVUT_2005_2024) - 1, -1, -1):

    annee_t = DN_DONNEES_NUNAVUT_2005_2024.loc[i, 'Annee']

    # Sauter l'année de référence
    if annee_t == base_year:
        continue

    # Équation 21 : VIIRS_t = 0 → PIB_t = 0
    viirs_t = DN_DONNEES_NUNAVUT_2005_2024.loc[i, 'VIIRS_SUM_RESAMPL']
    if pd.isna(viirs_t) or viirs_t == 0:
        DN_DONNEES_NUNAVUT_2005_2024.loc[i, 'PIB_REEL'] = 0
        continue

    # Trouver l'index de t+1
    next_idx = DN_DONNEES_NUNAVUT_2005_2024[
        DN_DONNEES_NUNAVUT_2005_2024['Annee'] == annee_t + 1
    ].index

    if len(next_idx) == 0:
        DN_DONNEES_NUNAVUT_2005_2024.loc[i, 'PIB_REEL'] = 0
        continue

    next_idx  = next_idx[0]
    pib_next  = DN_DONNEES_NUNAVUT_2005_2024.loc[next_idx, 'PIB_REEL']

    # Taux de l'année t+1 (croissance t -> t+1)
    g_next = DN_DONNEES_NUNAVUT_2005_2024.loc[next_idx, 'g_revisee']

    # Vérifications
    if pd.isna(pib_next) or pd.isna(g_next):
        DN_DONNEES_NUNAVUT_2005_2024.loc[i, 'PIB_REEL'] = 0
        continue

    # Équation 21 : PIB_t = PIB_{t+1} * exp(-g_{t+1})
    DN_DONNEES_NUNAVUT_2005_2024.loc[i, 'PIB_REEL'] = (
        pib_next * np.exp(-g_next)
    )

# ============================================================
# VÉRIFICATION
# ============================================================
print(
    DN_DONNEES_NUNAVUT_2005_2024[[
        'Annee', 'PIB_EN', 'VIIRS_SUM_RESAMPL',
        'g_revisee', 'PIB_REEL'
    ]].to_string()
)

################################# CALCUL LOG DIFF ET TAUX DE CROISSANCE
DN_DONNEES_NUNAVUT_2005_2024['Log_PIB_REEL'] = np.log(DN_DONNEES_NUNAVUT_2005_2024['PIB_REEL'])
DN_DONNEES_NUNAVUT_2005_2024['Diff_PIB_REEL'] =  DN_DONNEES_NUNAVUT_2005_2024['PIB_REEL'].diff()
DN_DONNEES_NUNAVUT_2005_2024['Diff_Log_PIB_REEL'] =  DN_DONNEES_NUNAVUT_2005_2024['Log_PIB_REEL'].diff()







#%% CORRELATION


###########################################################################################
                           ############ CORRELATION 
##########################################################################################                           

auto_PIB  = DN_DONNEES_NUNAVUT_2005_2024["Diff_PIB_REEL"].autocorr(lag=1)
auto_VIIRS = DN_DONNEES_NUNAVUT_2005_2024["Diff_VIIRS_SUM_RESAMPL"].autocorr(lag=1)
auto_POR  = DN_DONNEES_NUNAVUT_2005_2024["Diff_POR_CA"].autocorr(lag=1)

print("Autocorr PIB   :", auto_PIB)
print("Autocorr VIIRS :", auto_VIIRS)
print("Autocorr POR   :", auto_POR)


DN_DONNEES_NUNAVUT_2005_2024[
    ["Diff_PIB_REEL", "Diff_VIIRS_SUM_RESAMPL", "POR_CA"]
].corr()


#%% MODELE EMPLOI VAEMP

#####################################################################################################
###############          CALCUL A LADE DE LA POPULATION
###########################################################################

DATA_PIB_DN_2009_2024 = DN_DONNEES_NUNAVUT_2005_2024[(DN_DONNEES_NUNAVUT_2005_2024["Annee"] >= 2009) & (DN_DONNEES_NUNAVUT_2005_2024["Annee"] <= 2024)]


POPULATION_DN_PIB_2009_2024 = (
    DATA_PIB_DN_2009_2024
        .merge(EMPLOI_MINE, on="Annee", how="left")
        .merge(POPULATION_2009_2024, on="Annee", how="left")
)

# ── Clé VAOA — effectif des mines d'or EN PRODUCTION ──────────────────
# Règle reprise du modèle Statistique Canada : la clé « onces » (l.1707-1709)
# attribue mécaniquement une part nulle à une mine qui ne produit pas d'or
# cette année-là. On reproduit cette restriction avec l'indicatrice onces > 0 :
# Hope Bay n'entre donc dans la clé qu'en 2017-2021, Meliadine qu'à partir de
# 2019. Mine Goose est exclue de la VAOA comme dans le modèle StatCan
# (aucune production avant 2025) : elle ne reçoit que du SAMP.
_EMPL_OR_MBK = POPULATION_DN_PIB_2009_2024['Total_Empl_MK'].where(POPULATION_DN_PIB_2009_2024['GPMB_O'].fillna(0) > 0, 0)
_EMPL_OR_MEL = POPULATION_DN_PIB_2009_2024['Total_Empl_MEL'].where(POPULATION_DN_PIB_2009_2024['GPM_O'].fillna(0) > 0, 0)
_EMPL_OR_HB = POPULATION_DN_PIB_2009_2024['Total_Empl_HB'].where(POPULATION_DN_PIB_2009_2024['GPHB_O'].fillna(0) > 0, 0)

POPULATION_DN_PIB_2009_2024['Empl_OR'] = (_EMPL_OR_MBK + _EMPL_OR_MEL + _EMPL_OR_HB).replace(0, np.nan)

POPULATION_DN_PIB_2009_2024['VAOA_Empl_TETE'] = (POPULATION_DN_PIB_2009_2024['VAOA_EN'] / POPULATION_DN_PIB_2009_2024['Empl_OR'])

POPULATION_DN_PIB_2009_2024['VAOA_Empl_MBK'] = (_EMPL_OR_MBK * POPULATION_DN_PIB_2009_2024['VAOA_Empl_TETE'])

POPULATION_DN_PIB_2009_2024['VAOA_Empl_MEL'] = (_EMPL_OR_MEL * POPULATION_DN_PIB_2009_2024['VAOA_Empl_TETE'])

POPULATION_DN_PIB_2009_2024['VAOA_Empl_HB'] = (_EMPL_OR_HB * POPULATION_DN_PIB_2009_2024['VAOA_Empl_TETE'])



POPULATION_DN_PIB_2009_2024['SAMP_Empl_TETE'] = (POPULATION_DN_PIB_2009_2024['SAMP_EN'] / POPULATION_DN_PIB_2009_2024['Empl_Total'])

POPULATION_DN_PIB_2009_2024['SAMP_Empl_MBK'] = (POPULATION_DN_PIB_2009_2024['Total_Empl_MK'] * POPULATION_DN_PIB_2009_2024['SAMP_Empl_TETE'])

POPULATION_DN_PIB_2009_2024['SAMP_Empl_MEL'] = (POPULATION_DN_PIB_2009_2024['Total_Empl_MEL'] * POPULATION_DN_PIB_2009_2024['SAMP_Empl_TETE'])

POPULATION_DN_PIB_2009_2024['SAMP_Empl_HB'] = (POPULATION_DN_PIB_2009_2024['Total_Empl_HB'] * POPULATION_DN_PIB_2009_2024['SAMP_Empl_TETE'])

POPULATION_DN_PIB_2009_2024['SAMP_Empl_MR'] = (POPULATION_DN_PIB_2009_2024['Total_Empl_MR'] * POPULATION_DN_PIB_2009_2024['SAMP_Empl_TETE'])

POPULATION_DN_PIB_2009_2024['SAMP_Empl_BR'] = (POPULATION_DN_PIB_2009_2024['Total_Empl_BR'] * POPULATION_DN_PIB_2009_2024['SAMP_Empl_TETE'])




POPULATION_DN_PIB_2009_2024['PIB_MBK'] = (POPULATION_DN_PIB_2009_2024['SAMP_Empl_MBK'] + POPULATION_DN_PIB_2009_2024['VAOA_Empl_MBK'].fillna(0))

POPULATION_DN_PIB_2009_2024['PIB_MEL'] = (POPULATION_DN_PIB_2009_2024['SAMP_Empl_MEL'] + POPULATION_DN_PIB_2009_2024['VAOA_Empl_MEL'].fillna(0))

POPULATION_DN_PIB_2009_2024['PIB_HB'] = (POPULATION_DN_PIB_2009_2024['SAMP_Empl_HB'] + POPULATION_DN_PIB_2009_2024['VAOA_Empl_HB'].fillna(0))

# Mine Goose : SAMP seulement, comme PIB_BR_SC (l.2263) — pas de production d'or
POPULATION_DN_PIB_2009_2024['PIB_BR'] = (POPULATION_DN_PIB_2009_2024['SAMP_Empl_BR'])

POPULATION_DN_PIB_2009_2024['PIB_MR'] = (POPULATION_DN_PIB_2009_2024['VAF_EN'] + POPULATION_DN_PIB_2009_2024['SAMP_Empl_MR'])



POPULATION_DN_PIB_2009_2024['TX_PIB_MBK'] = ((POPULATION_DN_PIB_2009_2024['PIB_MBK'])/POPULATION_DN_PIB_2009_2024['PIB_EN'])*100

POPULATION_DN_PIB_2009_2024['TX_PIB_MEL'] = ((POPULATION_DN_PIB_2009_2024['PIB_MEL'])/POPULATION_DN_PIB_2009_2024['PIB_EN'])*100

POPULATION_DN_PIB_2009_2024['TX_PIB_HB'] = ((POPULATION_DN_PIB_2009_2024['PIB_HB'])/POPULATION_DN_PIB_2009_2024['PIB_EN'])*100

POPULATION_DN_PIB_2009_2024['TX_PIB_MR'] = ((POPULATION_DN_PIB_2009_2024['PIB_MR'])/POPULATION_DN_PIB_2009_2024['PIB_EN'])*100

POPULATION_DN_PIB_2009_2024['TX_PIB_BR'] = ((POPULATION_DN_PIB_2009_2024['PIB_BR'] )/POPULATION_DN_PIB_2009_2024['PIB_EN'])*100

POPULATION_DN_PIB_2009_2024['TX_VAEM_RV_TETE']  = POPULATION_DN_PIB_2009_2024['TX_PIB_MBK']  + POPULATION_DN_PIB_2009_2024['TX_PIB_MEL'] + POPULATION_DN_PIB_2009_2024['TX_PIB_HB'] + POPULATION_DN_PIB_2009_2024['TX_PIB_BR'] + POPULATION_DN_PIB_2009_2024['TX_PIB_MR']  






# ══════════════════════════════════════════════════════════════════════════════
# TABLEAUX DE RÉPARTITION — MODÈLE EMPLOI (même format que le modèle StatCan)
# ══════════════════════════════════════════════════════════════════════════════
# VAOA : mines d'or productrices, clé = part de leur effectif (Empl_OR).
# SAMP : cinq mines, clé = part de l'effectif total (Empl_Total).
# Fenêtre : 2009 jusqu'à la dernière année d'effectifs disponibles (calculée).
_rep_emp = POPULATION_DN_PIB_2009_2024.copy()
_rep_emp = _rep_emp[_rep_emp['Empl_Total'].notna()].sort_values('Annee').reset_index(drop=True)
_an_emp_deb, _an_emp_fin = int(_rep_emp['Annee'].min()), int(_rep_emp['Annee'].max())

for _sf in ['MBK', 'MEL', 'HB']:
    _rep_emp[f'TX_VAOA_Empl_{_sf}'] = _rep_emp[f'VAOA_Empl_{_sf}'] / _rep_emp['VAOA_EN'] * 100
_rep_emp['Total_VAOA_Empl'] = _rep_emp[['VAOA_Empl_MBK', 'VAOA_Empl_MEL', 'VAOA_Empl_HB']].sum(axis=1, min_count=1)
_rep_emp['Total_TX_VAOA_Empl'] = _rep_emp[['TX_VAOA_Empl_MBK', 'TX_VAOA_Empl_MEL', 'TX_VAOA_Empl_HB']].sum(axis=1, min_count=1)

for _sf in ['MBK', 'MEL', 'HB', 'MR', 'BR']:
    _rep_emp[f'TX_SAMP_Empl_{_sf}'] = _rep_emp[f'SAMP_Empl_{_sf}'] / _rep_emp['SAMP_EN'] * 100
_rep_emp['Total_SAMP_Empl'] = _rep_emp[['SAMP_Empl_MBK', 'SAMP_Empl_MEL', 'SAMP_Empl_HB',
                                        'SAMP_Empl_MR', 'SAMP_Empl_BR']].sum(axis=1, min_count=1)
_rep_emp['Total_TX_SAMP_Empl'] = _rep_emp[['TX_SAMP_Empl_MBK', 'TX_SAMP_Empl_MEL', 'TX_SAMP_Empl_HB',
                                           'TX_SAMP_Empl_MR', 'TX_SAMP_Empl_BR']].sum(axis=1, min_count=1)

# Années où la VAOA est positive sans mine d'or productrice : non allouée
_emp_vaoa_na = _rep_emp.loc[(_rep_emp['VAOA_EN'].fillna(0) > 0) & _rep_emp['Empl_OR'].isna(), 'Annee']
_txt_emp_vaoa_na = (f"Aucune mine d'or productrice en {_plages_annees(_emp_vaoa_na)} : "
                    "la VAOA de ces années n'est pas allouée (« --- »). ") if len(_emp_vaoa_na) else ""
# Années sans mine d'or en production et à VAOA nulle : répartition non définie
# (« --- »), expliquée comme dans le tableau du modèle Statistique Canada
_emp_vaoa_nul = _rep_emp.loc[_rep_emp['VAOA_EN'].eq(0) & _rep_emp['Empl_OR'].isna(), 'Annee']
_txt_emp_vaoa_na += ("« --- » : aucune mine d'or en production ; VAOA nulle, répartition non définie. "
                     if len(_emp_vaoa_nul) else "")
# Parts nulles du SAMP (mine sans effectif déclaré) : phrase affichée seulement si une part nulle existe
_txt_emp_samp_nul = ("Une valeur nulle signale que la mine ne déclare aucun effectif cette année-là."
                     if _rep_emp[['TX_SAMP_Empl_MBK', 'TX_SAMP_Empl_MEL', 'TX_SAMP_Empl_HB',
                                  'TX_SAMP_Empl_MR', 'TX_SAMP_Empl_BR']].eq(0).any().any() else "")

_cols_vaoa_emp = ['Annee', 'VAOA_EN',
                  'VAOA_Empl_MBK', 'TX_VAOA_Empl_MBK',
                  'VAOA_Empl_MEL', 'TX_VAOA_Empl_MEL',
                  'VAOA_Empl_HB',  'TX_VAOA_Empl_HB',
                  'Total_TX_VAOA_Empl']
_cols_samp_emp = ['Annee', 'SAMP_EN',
                  'SAMP_Empl_MBK', 'TX_SAMP_Empl_MBK',
                  'SAMP_Empl_MEL', 'TX_SAMP_Empl_MEL',
                  'SAMP_Empl_HB',  'TX_SAMP_Empl_HB',
                  'SAMP_Empl_MR',  'TX_SAMP_Empl_MR',
                  'SAMP_Empl_BR',  'TX_SAMP_Empl_BR',
                  'Total_TX_SAMP_Empl']
print(f"\n===== Modèle Emploi — VAOA allouée par mine (M$ CAD 2017), {_an_emp_deb}-{_an_emp_fin} =====")
print(_rep_emp[_cols_vaoa_emp].to_string(index=False, float_format=lambda x: f'{x:,.2f}'))
print(f"\n===== Modèle Emploi — SAMP alloué par mine (M$ CAD 2017), {_an_emp_deb}-{_an_emp_fin} =====")
print(_rep_emp[_cols_samp_emp].to_string(index=False, float_format=lambda x: f'{x:,.2f}'))

_xl_rep_emp = os.path.join(tab_dir, 'tableau_repartition_Emploi.xlsx')
with pd.ExcelWriter(_xl_rep_emp, engine='openpyxl') as _writer:
    _rep_emp[_cols_vaoa_emp].to_excel(_writer, sheet_name='VAOA_Emploi', index=False)
    _rep_emp[_cols_samp_emp].to_excel(_writer, sheet_name='SAMP_Emploi', index=False)
print(f"  ✔ Excel sauvegardé : {_xl_rep_emp}")

_pivot_mines_to_latex(
    _rep_emp,
    mines_def=[
        ('Meadowbank', 'VAOA_Empl_MBK',   'TX_VAOA_Empl_MBK'),
        ('Meliadine',  'VAOA_Empl_MEL',   'TX_VAOA_Empl_MEL'),
        ('Hope Bay',   'VAOA_Empl_HB',    'TX_VAOA_Empl_HB'),
        ('Total',      'Total_VAOA_Empl', 'Total_TX_VAOA_Empl'),
    ],
    caption=(r"Modèle Emploi : allocation de la valeur ajoutée aurifère (VAOA) par mine d'or "
             r'--- valeurs en M\$~CAD~2017 et parts en~\%, ' + f'{_an_emp_deb}--{_an_emp_fin}'),
    label='tab:vaoa_emploi',
    fichier='tableau_VAOA_Emploi.tex',
    note=(r"\textit{Note :} \% : part de chaque mine d'or en production dans la VAOA de l'année, "
          r'au prorata de ses effectifs (section~\ref{subsec:modele_emploi}). ' + _txt_emp_vaoa_na),
    decimals_m=2, decimals_p=1
)

_pivot_mines_to_latex(
    _rep_emp,
    mines_def=[
        ('Meadowbank', 'SAMP_Empl_MBK',   'TX_SAMP_Empl_MBK'),
        ('Meliadine',  'SAMP_Empl_MEL',   'TX_SAMP_Empl_MEL'),
        ('Hope Bay',   'SAMP_Empl_HB',    'TX_SAMP_Empl_HB'),
        ('Baffinland', 'SAMP_Empl_MR',    'TX_SAMP_Empl_MR'),
        ('Goose',      'SAMP_Empl_BR',    'TX_SAMP_Empl_BR'),
        ('Total',      'Total_SAMP_Empl', 'Total_TX_SAMP_Empl'),
    ],
    caption=(r'Modèle Emploi : allocation du soutien aux activités minières (SAMP) par mine '
             r'--- valeurs en M\$~CAD~2017 et parts en~\%, ' + f'{_an_emp_deb}--{_an_emp_fin}'),
    label='tab:samp_emploi',
    fichier='tableau_SAMP_Emploi.tex',
    note=(r"\textit{Note :} \% : part de chaque mine dans le SAMP de l'année, au prorata de ses "
          r'effectifs (section~\ref{subsec:modele_emploi}). ' + _txt_emp_samp_nul),
    decimals_m=2, decimals_p=1
)


#%% REGRESSION LOG

###########################################################################################
                           ############ REGRESSION 
##########################################################################################                           

#################################### CREATION VARIABLE DE RETARD 
## 2. Créer les variables retardées
# Pour le retard d'une période (lag 1)
DN_DONNEES_NUNAVUT_2005_2024['POR_CA_lag1'] = DN_DONNEES_NUNAVUT_2005_2024['Diff_POR_CA'].shift(1)
DN_DONNEES_NUNAVUT_2005_2024['Log_POR_CA_lag1'] = DN_DONNEES_NUNAVUT_2005_2024['Diff_Log_POR_CA'].shift(1)

################################# SELECTION ANNEE 2005 A 2022
# Supprimer les lignes avec NaN dans les variables d'intérêt
DATA_PIB_DN_SELECT_LOG = DN_DONNEES_NUNAVUT_2005_2024.dropna(subset=['Log_PIB_REEL', 'Log_VIIRS_SUM_RESAMPL'])
DATA_PIB_DN_SELECT_DIFF = DN_DONNEES_NUNAVUT_2005_2024.dropna(subset=['Diff_PIB_REEL', 'Diff_VIIRS_SUM_RESAMPL'])
DATA_PIB_DN_SELECT_DIFF_LOG = DN_DONNEES_NUNAVUT_2005_2024.dropna(subset=['Diff_Log_PIB_REEL', 'Diff_Log_VIIRS_SUM_RESAMPL' ])





#################################################################################
######################### REGRESSSION LOG ##########################################

Log_POP_NUN = DATA_PIB_DN_SELECT_LOG["Log_POP"]
Log_DN = DATA_PIB_DN_SELECT_LOG[["Log_VIIRS_SUM_RESAMPL"]]
Log_PIB = DATA_PIB_DN_SELECT_LOG["Log_PIB_EN"]
Log_VAEMP = DATA_PIB_DN_SELECT_LOG["Log_VAEMP_EN"]
Log_POR = DATA_PIB_DN_SELECT_LOG["Log_POR_CA"]
POR = DATA_PIB_DN_SELECT_LOG["POR_CA"]
Log_PROD_MINE = DATA_PIB_DN_SELECT_LOG["Log_PROD_MINE_CAD_EN"]

POR_CT = sm.add_constant(POR)
Log_POR_CT = sm.add_constant(Log_POR)
Log_DN_CT = sm.add_constant(Log_DN)
Log_VAEMP_CT = sm.add_constant(Log_VAEMP)
Log_PROD_MINE_CT = sm.add_constant(Log_PROD_MINE)
Log_POP_NUN_CT = sm.add_constant(Log_POP_NUN)

MODEL_LOG_PIB_DN = sm.OLS(Log_PIB, Log_DN_CT).fit(cov_type='HC0')  # White
print("Méthode MCO (covariance robuste de White / HC0):")
print(MODEL_LOG_PIB_DN.summary())

MODEL_LOG_PIB_POP = sm.OLS(Log_PIB, Log_POP_NUN_CT).fit(cov_type='HC3')
print(MODEL_LOG_PIB_POP.summary())

MODEL_LOG_DN_POP = sm.OLS(Log_DN, Log_POP_NUN_CT).fit(cov_type='HC3')
print(MODEL_LOG_DN_POP.summary())

MODEL_LOG_PROD_DN = sm.OLS(Log_PROD_MINE, Log_DN_CT).fit(cov_type='HC3')
print(MODEL_LOG_PROD_DN.summary())

MODEL_LOG_PIB_PROD = sm.OLS(Log_PIB, Log_PROD_MINE_CT).fit(cov_type='HC3')
print(MODEL_LOG_PIB_PROD.summary())

MODEL_LOG_VAEMP_DN = sm.OLS(Log_VAEMP, Log_DN_CT).fit(cov_type='HC3')
print(MODEL_LOG_VAEMP_DN.summary())

# Créer un DataFrame avec toutes les variables explicatives
#X = pd.DataFrame({
#    'Log_DN_CT': Log_DN_CT,
#    'Log_POP_NUN_CT': Log_POP_NUN_CT
#})

# Ajouter une constante (intercept)
#X = sm.add_constant(X)

#MODEL_LOG_PIB_DN = sm.OLS(Log_PIB, X).fit()
#

#print(MODEL_LOG_PIB_DN.summary())
# Matrice des variables explicatives : Log_DN + Log_PROD_MINE
Log_DN_PROD = DATA_PIB_DN_SELECT_LOG[["Log_VIIRS_SUM_RESAMPL", "Log_PROD_MINE_CAD_EN"]]
# Ajout de la constante
Log_DN_PROD_CT = sm.add_constant(Log_DN_PROD)
# Régression
MODEL_LOG_PIB_DN_PROD = sm.OLS(Log_PIB, Log_DN_PROD_CT).fit(cov_type='HC3')
# Résultats
print(MODEL_LOG_PIB_DN_PROD.summary())



#%% MODÈLE LOG
# =============================================================================
# 1. Définir les phases minières
# =============================================================================
VIIRS_MINE = DMSP_VIIRS_MINE_2000_2024[["Nom","Annee", "VIIRS_SUM_RESAMPL"]].copy()

VIIRS_MINE = compute_log_and_diff_lum(
    VIIRS_MINE, value_col="VIIRS_SUM_RESAMPL", group_col="Nom"
)

# Règle unique (« production effective ») : un site est compté en
# production les années où une production y est déclarée dans DONNEES_NUNAVUT
# — onces d'or (GPMB_O, GPHB_O, GPM_O > 0), tonnes de fer (IPB_T > 0), carats
# de diamant (Jericho) et, pour Lupin, VAOA_EN > 0 sans autre mine d'or
# productrice —, soit la règle des indicatrices Prod_* des modèles
# d'allocation, de CALENDRIER_TYPE_PHASE et du Gantt. Les autres années, le
# site compte parmi les projets non producteurs (phase « exploration » :
# exploration, construction ou suspension), de son entrée au calendrier
# jusqu'à sa fermeture (Lupin après 2005, Jericho après 2008).
# Un modèle à trois catégories ne distingue pas la construction de
# l'exploration, mais la distingue de la production (regroupement retenu).
PHASES_MINES = {
    "Meadowbank": [
        {"phase": "exploration",   "debut": 2000, "fin": 2009},   # construction 2008-2009
        {"phase": "production",    "debut": 2010, "fin": None},
    ],
    "Baffinland": [
        {"phase": "exploration",   "debut": 2006, "fin": 2013},   # construction 2012-2013
        {"phase": "production",    "debut": 2014, "fin": None},
    ],
    "Meliadine": [
        {"phase": "exploration",   "debut": 2009, "fin": 2018},   # construction 2017-2018
        {"phase": "production",    "debut": 2019, "fin": None},
    ],
    "Hope Bay": [
        {"phase": "exploration",   "debut": 2008, "fin": 2016},   # suspension 2012, construction 2013-2016
        {"phase": "production",    "debut": 2017, "fin": 2021},
        {"phase": "exploration",   "debut": 2022, "fin": None},
    ],
    # Mines historiques : production jusqu'à la fermeture, puis hors du parc
    "Lupin": [
        {"phase": "production",    "debut": 2000, "fin": 2005},
    ],
    "Jericho": [
        {"phase": "exploration",   "debut": 2000, "fin": 2005},
        {"phase": "production",    "debut": 2006, "fin": 2008},
    ],
    # Projets majeurs récents
    "Goose (Back River)": [
        {"phase": "exploration",   "debut": 2009, "fin": 2024},   # construction 2021-2024
        {"phase": "production",    "debut": 2025, "fin": None},
    ],
}

# =============================================================================
# 2. Convertir le dictionnaire en DataFrame
# =============================================================================

rows_phases = []
for mine, phases in PHASES_MINES.items():
    for p in phases:
        rows_phases.append({
            "mine": mine,
            "phase": p["phase"],
            "debut": p["debut"],
            "fin": p["fin"]
        })

table_phases = pd.DataFrame(rows_phases)
table_phases["debut"] = table_phases["debut"].astype(int)
table_phases["fin"]   = table_phases["fin"].astype("Int64")

# =============================================================================
# 3. Développer les phases par année
# =============================================================================

annee_max = int(DATA_PIB_DN_SELECT_LOG["Annee"].max())

rows_time = []
for _, r in table_phases.iterrows():
    debut = int(r["debut"])
    fin   = int(r["fin"]) if pd.notna(r["fin"]) else annee_max

    for an in range(debut, fin + 1):
        rows_time.append({
            "Annee": an,
            "mine":  r["mine"],
            "phase": r["phase"]
        })

table_time = pd.DataFrame(rows_time)

# =============================================================================
# 4. Créer les comptages (nombre de mines par phase et par année)
# =============================================================================

table_dummies = pd.get_dummies(table_time["phase"], prefix="phase", dtype=int)
table_time_full = pd.concat([table_time, table_dummies], axis=1)

# Base annuelle agrégée → comptage : nombre de mines en exploration/production
table_time_year = (
    table_time_full
    .groupby("Annee", as_index=False)[["phase_exploration", "phase_production"]]
    .sum()
    .rename(columns={
        "phase_exploration": "n_mines_exploration",
        "phase_production":  "n_mines_production"
    })
)

# Base mine-année → pour chaque mine, 0 ou 1 selon sa phase propre
table_time_mine = (
    table_time_full
    .groupby(["Annee", "mine"], as_index=False)[["phase_exploration", "phase_production"]]
    .sum()
    .rename(columns={
        "phase_exploration": "n_mines_exploration",
        "phase_production":  "n_mines_production"
    })
)

# =============================================================================
# 5. Fusion avec la base principale
# =============================================================================

table_MCO = DATA_PIB_DN_SELECT_LOG.copy()
table_MCO = table_MCO.merge(table_time_year, on="Annee", how="left")

for col in ["n_mines_exploration", "n_mines_production"]:
    if col not in table_MCO.columns:
        table_MCO[col] = 0
    table_MCO[col] = table_MCO[col].fillna(0)

# =============================================================================
# 6. Définir Y et X
# =============================================================================

table_MCO["Log_PIB"] = table_MCO["Log_PIB_EN"]

y = table_MCO["Log_PIB"]
X = table_MCO[["Log_VIIRS_SUM_RESAMPL", "n_mines_exploration", "n_mines_production"]]
X = sm.add_constant(X, has_constant="add")

# =============================================================================
# 7. Nettoyer
# =============================================================================

data_model = pd.concat([y, X], axis=1)
data_model = data_model.replace([np.inf, -np.inf], np.nan).dropna()

y_clean = data_model["Log_PIB"]
X_clean = data_model.drop(columns=["Log_PIB"])

# =============================================================================
# 8. Estimation
# =============================================================================

MODEL_LOG_PIB_DN_PH = sm.OLS(y_clean, X_clean).fit(cov_type="HAC", cov_kwds={"maxlags": 2})

print("Méthode MCO — comptage de mines par phase (covariance HAC, maxlags=2) :")
print(MODEL_LOG_PIB_DN_PH.summary())

# =============================================================================
# 9. Préparation de VIIRS_MINE
# =============================================================================

nom_to_mine = {
    "Mine_Baffinland": "Baffinland",
    "Mine_Meadowbank": "Meadowbank",
    "Mine_Meliadine":  "Meliadine",
    "Mine_Hope_Bay":   "Hope Bay",
    "Mine_Goose":      "Goose (Back River)",   # clé de PHASES_MINES (exploration 2009-2024, production 2025)
}

VIIRS_MINE["mine"] = VIIRS_MINE["Nom"].map(nom_to_mine)

# Supprimer les anciennes colonnes si elles existent déjà
cols_phase = ["n_mines_exploration", "n_mines_production",
              "phase_exploration",   "phase_production"]   # nettoyage défensif
VIIRS_MINE = VIIRS_MINE.drop(columns=[c for c in cols_phase if c in VIIRS_MINE.columns])

VIIRS_MINE = VIIRS_MINE.merge(
    table_time_mine[["Annee", "mine", "n_mines_exploration", "n_mines_production"]],
    on=["Annee", "mine"],
    how="left"
)

for col in ["n_mines_exploration", "n_mines_production"]:
    VIIRS_MINE[col] = VIIRS_MINE[col].fillna(0)

# =============================================================================
# 10. Prédiction sur VIIRS_MINE
# =============================================================================

X_pred = VIIRS_MINE[[
    "Log_VIIRS_SUM_RESAMPL",
    "n_mines_exploration",
    "n_mines_production",
]].copy()

X_pred = X_pred.replace([np.inf, -np.inf], np.nan)
X_pred = sm.add_constant(X_pred, has_constant="add")

mask_pred = X_pred.notna().all(axis=1)

VIIRS_MINE["PRED_PIB_LOG_MINE"] = np.nan
VIIRS_MINE.loc[mask_pred, "PRED_PIB_LOG_MINE"] = MODEL_LOG_PIB_DN_PH.predict(X_pred.loc[mask_pred])

sigma2 = MODEL_LOG_PIB_DN_PH.mse_resid
VIIRS_MINE["PRED_PIB_MINE_LOG"] = np.exp(
    VIIRS_MINE["PRED_PIB_LOG_MINE"] + sigma2 / 2
)

PRED_PIB_MINE = VIIRS_MINE[['Nom', 'Annee', 'PRED_PIB_MINE_LOG']]


PIB_ANNUEL_LOG = PRED_PIB_MINE.groupby('Annee')['PRED_PIB_MINE_LOG'].sum().reset_index()
PIB_PAR_MINE = PRED_PIB_MINE.groupby('Nom')['PRED_PIB_MINE_LOG'].mean().reset_index()

VIIRS_MINE_2005_2024 = VIIRS_MINE[(VIIRS_MINE["Annee"] >= 2005) & (VIIRS_MINE["Annee"] <= 2024)]
PIB_REEL_SEL = DN_DONNEES_NUNAVUT_2005_2024[["Annee", "PIB_EN"]]

# Fusion sur l'année
TABLE_VIIRS_MINE_2005_2024 = VIIRS_MINE_2005_2024.merge(PIB_REEL_SEL, on="Annee", how="left")

TABLE_VIIRS_MINE_2005_2024["TX_PRED_PIB_MINE_LOG"] = (TABLE_VIIRS_MINE_2005_2024["PRED_PIB_MINE_LOG"] / TABLE_VIIRS_MINE_2005_2024["PIB_EN"])*100


# =============================================================================
# MODÈLE IV — observabilité (instrument composite) de Log_VIIRS_SUM_RESAMPL
# -----------------------------------------------------------------------------
# DIAGNOSTIC SEULEMENT. Retiré en V33, rétabli en V45 pour montrer que
# l'instrumentation de ln(DN) a été testée et qu'elle échoue (instrument
# faible). Ce modèle n'alimente AUCUNE autre sortie : ni prédiction par mine,
# ni ensemble de modèles, ni validation externe, ni Chen, ni score, ni figure.
# L'élasticité retenue reste celle des MCO à phases (MODEL_LOG_PIB_DN_PH).
# Sorties : colonnes (3) et (4) du tableau comparaison_modeles et lignes
# « 2SLS (log-log) » du tableau des tests diagnostiques.
# -----------------------------------------------------------------------------
# Hypothèse : observabilite → Log_VIIRS_SUM_RESAMPL (mesure satellite
#               favorisée par les conditions d'observation : ciel clair et
#               nuit astronomique)
#             observabilite ✗→ Log_PIB  (restriction d'exclusion)
#
# observabilite = h_obs / nombre d'heures de l'année : part annuelle d'heures
# d'observation effective (fichier instrument_composite_nunavut_annuel).
#
# Signe attendu en première étape : β_observabilité > 0.
# =============================================================================

# ---------------------------------------------------------------------------
# 1. Fusionner l'instrument avec le panel principal (échantillon des MCO)
# ---------------------------------------------------------------------------

table_iv = table_MCO.merge(
    instrument_composite[["Annee", "observabilite"]], on="Annee", how="left"
)

table_iv["Log_PIB"] = table_iv["Log_PIB_EN"]

# ---------------------------------------------------------------------------
# 2. Construire les matrices (variables)
# ---------------------------------------------------------------------------

cols_needed = ["Log_PIB", "Log_VIIRS_SUM_RESAMPL", "observabilite",
               "n_mines_exploration", "n_mines_production"]
data_iv = (
    table_iv[cols_needed]
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
)

dep    = data_iv["Log_PIB"]
endog  = data_iv[["Log_VIIRS_SUM_RESAMPL"]]                    # variable endogène
exog   = sm.add_constant(                                      # exogènes incluses
    data_iv[["n_mines_exploration", "n_mines_production"]],
    has_constant="add"
)

# ---------------------------------------------------------------------------
# 3. Première étape (diagnostic de pertinence) — MCO, HAC à 2 retards
# ---------------------------------------------------------------------------

first_stage = sm.OLS(
    data_iv["Log_VIIRS_SUM_RESAMPL"],
    pd.concat([exog, data_iv[["observabilite"]]], axis=1)
).fit(cov_type="HAC", cov_kwds={"maxlags": 2})

_an_iv = table_iv.loc[data_iv.index, "Annee"]
print("\n=== MODÈLE IV (diagnostic) — PREMIÈRE ÉTAPE : "
      "Log_VIIRS_SUM_RESAMPL ~ observabilite + contrôles ===")
print(f"Échantillon IV : {len(data_iv)} observations "
      f"({int(_an_iv.min())}-{int(_an_iv.max())})")
print(first_stage.summary())
print(f"\nF global 1re étape (tous régresseurs) : {first_stage.fvalue:.3f}")
_t_obs_fs = float(first_stage.tvalues["observabilite"])
print(f"F PARTIEL de l'instrument (t² observabilité, HAC 2 retards) : {_t_obs_fs**2:.4f}  "
      f"(p = {float(first_stage.pvalues['observabilite']):.4f} ; "
      f"seuil de pertinence usuel : F > 10)")

# ---------------------------------------------------------------------------
# 4. Deuxième étape : IV-2SLS (linearmodels)
# ---------------------------------------------------------------------------
# linearmodels combine exog + instruments en interne : pas de constante dans
# instruments (elle est déjà dans exog). Covariance à noyau (HAC) comme en V32.

MODEL_IV = IV2SLS(
    dependent   = dep,
    exog        = exog,                          # const + n_mines_*
    endog       = endog,                         # Log_VIIRS_SUM_RESAMPL
    instruments = data_iv[["observabilite"]],    # observabilité, sans const
).fit(cov_type="kernel")

print("\n=== MODÈLE IV (diagnostic) — DEUXIÈME ÉTAPE : IV-2SLS ===")
print(MODEL_IV.summary)
print(f"Covariance 2e étape : {MODEL_IV.cov_config}")
print("\n=== MODÈLE IV (diagnostic) — PREMIÈRE ÉTAPE (linearmodels, même covariance) ===")
print(MODEL_IV.first_stage)

# ---------------------------------------------------------------------------
# 5. Test de Hausman (endogénéité) — Wu-Hausman inclus dans linearmodels
# ---------------------------------------------------------------------------

print("\n=== TEST D'ENDOGÉNÉITÉ (Wu-Hausman) ===")
print(MODEL_IV.wu_hausman())   # H0 : Log_VIIRS_SUM_RESAMPL est exogène




#%% REGRESION TAUX DE CROISSANCE

##################################################################################
######################### REGRESION TAUX DE CROISSANCE #####################################
Diff_Log_POP_NUN = DATA_PIB_DN_SELECT_DIFF_LOG["Diff_Log_POP"]
Diff_Log_DN = DATA_PIB_DN_SELECT_DIFF_LOG[["Diff_Log_VIIRS_SUM_RESAMPL"]]
Diff_Log_PIB = DATA_PIB_DN_SELECT_DIFF_LOG["Diff_Log_PIB_REEL"]
Diff_Log_VAEMP = DATA_PIB_DN_SELECT_DIFF_LOG["Diff_Log_VAEMP_EN"]
Diff_Log_POR = DATA_PIB_DN_SELECT_DIFF_LOG["Diff_Log_POR_CA"]
Diff_POR = DATA_PIB_DN_SELECT_DIFF_LOG["POR_CA"]
Diff_Log_PROD_MINE = DATA_PIB_DN_SELECT_DIFF_LOG["Diff_Log_PROD_MINE_CAD_EN"]

POR_CT = sm.add_constant(POR)
Diff_Log_POR_CT = sm.add_constant(Diff_Log_POR)
Diff_Log_DN_CT = sm.add_constant(Diff_Log_DN)
Diff_Log_VAEMP_CT = sm.add_constant(Diff_Log_VAEMP)
Diff_Log_PROD_MINE_CT = sm.add_constant(Diff_Log_PROD_MINE)
Diff_Log_POP_NUN_CT = sm.add_constant(Diff_Log_POP_NUN)

MODEL_Diff_LOG_PIB_DN = sm.OLS(Diff_Log_PIB, Diff_Log_DN_CT).fit(cov_type='HC3')
print(MODEL_Diff_LOG_PIB_DN.summary())

#MODEL_Diff_LOG_VAEMP_DN = sm.OLS(Diff_Log_VAEMP, Diff_Log_DN_CT).fit(cov_type='HC3')
#print(MODEL_Diff_LOG_VAEMP_DN.summary())

#MODEL_Diff_LOG_PROD_DN = sm.OLS(Diff_Log_DN, Diff_Log_PROD_MINE_CT).fit(cov_type='HC3')
#print(MODEL_Diff_LOG_PROD_DN.summary())

MODEL_Diff_LOG_PIB_PROD = sm.OLS(Diff_Log_PIB, Diff_Log_PROD_MINE_CT).fit(cov_type='HC3')
print(MODEL_Diff_LOG_PIB_PROD.summary())

MODEL_Diff_LOG_POP_NUNAVUT = sm.OLS(Diff_Log_PIB, Diff_Log_POP_NUN_CT).fit(cov_type='HC3')
print(MODEL_Diff_LOG_POP_NUNAVUT.summary())





#%% REGRESSION DIFF
###########################################################################################
######################## REGRESSION DIFF ##########################
                           
Diff_DN = DATA_PIB_DN_SELECT_DIFF[["Diff_VIIRS_SUM_RESAMPL"]]
Diff_PIB = DATA_PIB_DN_SELECT_DIFF["Diff_PIB_REEL"]
Diff_VAEMP = DATA_PIB_DN_SELECT_DIFF["Diff_VAEMP_EN"]
Diff_POR = DATA_PIB_DN_SELECT_DIFF["Diff_POR_CA"]
Diff_PROD_MINE = DATA_PIB_DN_SELECT_DIFF["Diff_PROD_MINE_CAD_EN"]

POR_CT = sm.add_constant(POR)
Diff_POR_CT = sm.add_constant(Diff_POR)
Diff_DN_CT = sm.add_constant(Diff_DN)
Diff_VAEMP_CT = sm.add_constant(Diff_VAEMP)
Diff_PROD_MINE_CT = sm.add_constant(Diff_PROD_MINE)

MODEL_Diff_PIB_DN = sm.OLS(Diff_PIB, Diff_DN_CT).fit(cov_type='HC3')
print(MODEL_Diff_PIB_DN.summary())

MODEL_Diff_VAEMP_DN = sm.OLS(Diff_VAEMP, Diff_DN_CT).fit(cov_type='HC3')
print(MODEL_Diff_VAEMP_DN.summary())

MODEL_Diff_PROD_DN = sm.OLS(Diff_DN, Diff_PROD_MINE_CT).fit(cov_type='HC3')
print(MODEL_Diff_PROD_DN.summary())

MODEL_Diff_PIB_PROD = sm.OLS(Diff_PIB, Diff_PROD_MINE_CT).fit(cov_type='HC3')
print(MODEL_Diff_PIB_PROD.summary())

#%% TABLEAU RÉGRÉSSION
#
# Colonnes (3)-(4) : modèle IV diagnostique (instrument faible, cf. MODEL_IV)
stargazer_PIB_Log = Stargazer([MODEL_LOG_PIB_DN, MODEL_LOG_PIB_DN_PH,
                               first_stage, MODEL_IV])
stargazer_PIB_Log.title("Régression du PIB du Nunavut sur la luminosité nocturne --- MCO et IV-2SLS")
stargazer_PIB_Log.custom_columns(
    ["MCO simple", "MCO phases", "IV 1re étape", "IV 2e étape"],
    [1, 1, 1, 1]
)
# Libellés des régresseurs (repris par les lignes VIF des tests diagnostiques)
_LIB_COV_REG = {
    "const": "Constante",
    "Log_VIIRS_SUM_RESAMPL": "ln(DN)",
    "n_mines_exploration": "Projets non prod.",
    "n_mines_production":  "Mines prod.",
}
stargazer_PIB_Log.rename_covariates({**_LIB_COV_REG, "observabilite": "Observabilité"})
stargazer_PIB_Log.dependent_variable_name("ln(PIB) ; ln(DN) en 1re étape")
stargazer_PIB_Log.covariate_order([
    "const",
    "Log_VIIRS_SUM_RESAMPL",
    "n_mines_exploration",
    "n_mines_production",
    "observabilite",
])
# =============================================================================
# BLOC « QUALITÉ D'AJUSTEMENT » : LIGNES RECALCULÉES
# -----------------------------------------------------------------------------
# Les lignes automatiques de Stargazer (« Residual Std. Error », « F
# Statistic ») sont remplacées par des lignes calculées explicitement sur les
# objets statsmodels et libellées en français (ddl = degrés de liberté) :
# erreur-type des résidus et statistique F de chaque colonne MCO. Cette F est
# le test de Wald de nullité des pentes que statsmodels calcule avec la
# matrice de covariance du modèle (HC0, HAC) : ce n'est pas la F classique.
#
# La colonne (4) (MODEL_IV) est un objet linearmodels.IV2SLS : le traducteur
# linearmodels de Stargazer y écrirait une « Residual Std. Error » fausse
# (racine de la somme des carrés EXPLIQUÉE et non des résidus) et une
# « F Statistic » de Wald dont les ddl comptent la constante. L'erreur-type
# des résidus y est recalculée (resid_ss / df_resid), la ligne F y est laissée
# vide et les diagnostics propres au 2SLS sont ajoutés (F de 1re étape sur
# l'instrument exclu, p-valeur de Wu-Hausman). Le R² affiché est le R²
# structurel de linearmodels.
# =============================================================================
stargazer_PIB_Log.show_residual_std_err = False   # remplacée par la ligne 1)
stargazer_PIB_Log.show_f_statistic      = False   # remplacée par la ligne 2)

# 1) Erreur-type des résidus : colonnes MCO (1) à (3) et colonne 2SLS (4)
def _sigma_ols(_m):                                  # objets statsmodels
    return f"{np.sqrt(_m.mse_resid):.3f} (ddl = {int(_m.df_resid)})"
_sigma_iv_reg = np.sqrt(float(MODEL_IV.resid_ss) / int(MODEL_IV.df_resid))
stargazer_PIB_Log.add_line(
    "Erreur-type des résidus",
    [_sigma_ols(MODEL_LOG_PIB_DN), _sigma_ols(MODEL_LOG_PIB_DN_PH),
     _sigma_ols(first_stage),
     f"{_sigma_iv_reg:.3f} (ddl = {int(MODEL_IV.df_resid)})"],
    LineLocation.FOOTER_BOTTOM,
)

# 2) Statistique F de nullité des pentes (Wald, covariance du modèle ; statsmodels)
def _f_ols(_m):
    return f"{_m.fvalue:.2f} (ddl = {int(_m.df_model)} ; {int(_m.df_resid)})"
stargazer_PIB_Log.add_line(
    "Statistique F",
    [_f_ols(MODEL_LOG_PIB_DN), _f_ols(MODEL_LOG_PIB_DN_PH), _f_ols(first_stage), ""],
    LineLocation.FOOTER_BOTTOM,
)

# 3) Diagnostics propres au 2SLS (colonne 4) : F de 1re étape sur l'instrument
#    exclu (test d'instrument faible) et p-valeur du test de Wu-Hausman.
_fs_f_reg, _fs_p_reg = float("nan"), float("nan")
try:
    _diag = MODEL_IV.first_stage.diagnostics      # index = endogène ; colonnes = stats
    _endog_name = _diag.index[0]
    _fs_f_reg = float(_diag.loc[_endog_name, "f.stat"])
    _fs_p_reg = float(_diag.loc[_endog_name, "f.pval"])
except Exception:
    try:                                          # repli : F partiel de l'instrument exclu
        _fs_f_reg = float(first_stage.tvalues["observabilite"]) ** 2
        _fs_p_reg = float(first_stage.pvalues["observabilite"])
    except Exception:
        pass                                      # NaN : traité comme instrument faible
_wh_p_reg = float("nan")
try:
    _wh_p_reg = float(MODEL_IV.wu_hausman().pval)
except Exception:
    pass
_fs_txt_reg = "n.d." if np.isnan(_fs_f_reg) else f"{_fs_f_reg:.4f}"
_wh_txt_reg = "n.d." if np.isnan(_wh_p_reg) else f"{_wh_p_reg:.3f}"

# Seuil usuel de Staiger et Stock (1997) et Stock et Yogo (2005) : un F de
# première étape inférieur à 10 sur l'instrument exclu (observabilité) signale
# un instrument faible ; le 2SLS est alors biaisé vers les MCO et ses
# écarts-types ne sont pas fiables. Quel que soit ce F, le modèle IV reste
# DIAGNOSTIQUE : aucune autre sortie n'en dépend. Un F non calculable (n.d.)
# est traité comme un instrument faible.
_SEUIL_F_IV = 10
_IV_INSTRUMENT_FAIBLE = not (np.isfinite(_fs_f_reg) and _fs_f_reg >= _SEUIL_F_IV)
if _IV_INSTRUMENT_FAIBLE:
    print(f"\n  ⚠ IV : instrument faible (F de 1re étape = {_fs_txt_reg} < {_SEUIL_F_IV}, "
          "règle empirique de Staiger et Stock) — l'IV est présenté à titre diagnostique "
          "seulement (tableau des régressions, tests diagnostiques) ; il n'entre dans "
          "aucune autre sortie et l'élasticité retenue reste celle des MCO.")
else:
    print(f"\n  IV : F de 1re étape = {_fs_txt_reg} >= {_SEUIL_F_IV} — l'IV reste présenté "
          "à titre diagnostique seulement ; il n'entre dans aucune autre sortie.")

stargazer_PIB_Log.add_line(
    "F 1re étape (instrument)", ["", "", "", _fs_txt_reg], LineLocation.FOOTER_BOTTOM)
stargazer_PIB_Log.add_line(
    "Wu-Hausman (p)",           ["", "", "", _wh_txt_reg], LineLocation.FOOTER_BOTTOM)

# Type d'erreurs-types de chaque colonne, lu sur les objets statsmodels
def _cov_fr(_m):
    if _m.cov_type == "HAC":
        return f"HAC (Newey-West, {_m.cov_kwds['maxlags']} retards)"
    return {"HC0": "robustes de White (HC0)",
            "nonrobust": "classiques"}.get(_m.cov_type, f"robustes ({_m.cov_type})")

# Covariance de la colonne 2SLS (linearmodels) : noyau et largeur de bande
# lus sur l'objet estimé
def _cov_iv_fr(_m):
    _cfg = dict(getattr(_m, "cov_config", {}) or {})
    if _m.cov_type != "kernel":
        return f"robustes ({_m.cov_type})"
    _noyau = {"bartlett": "Newey-West, noyau de Bartlett", "parzen": "noyau de Parzen",
              "qs": "noyau quadratique spectral"}.get(_cfg.get("kernel"), f"noyau {_cfg.get('kernel')}")
    _bw_iv = _cfg.get("bandwidth")
    if isinstance(_bw_iv, (int, float, np.integer, np.floating)):
        _bw_iv = (str(int(_bw_iv)) if float(_bw_iv).is_integer()
                  else f"{float(_bw_iv):.2f}".replace(".", ","))
    return f"HAC ({_noyau}, largeur de bande {_bw_iv})"

# Colonnes (2) et (3) : même covariance (HAC à 2 retards) -> une seule mention
if _cov_fr(MODEL_LOG_PIB_DN_PH) == _cov_fr(first_stage):
    _txt_cov_23 = f"{_cov_fr(MODEL_LOG_PIB_DN_PH)} en colonnes (2) et (3)"
else:
    _txt_cov_23 = (f"{_cov_fr(MODEL_LOG_PIB_DN_PH)} en colonne (2), "
                   f"{_cov_fr(first_stage)} en colonne (3)")

_notes_reg = [
    f"Erreurs-types entre parenthèses : {_cov_fr(MODEL_LOG_PIB_DN)} en colonne (1), "
    f"{_txt_cov_23}, {_cov_iv_fr(MODEL_IV)} en colonne (4).",
    "Variable dépendante : ln(PIB), sauf en (3) : ln(DN) ; en (3) et (4), ln(DN) est "
    "instrumenté par l'observabilité satellitaire (section~\\ref{subsec:modele_log}) ; "
    "R$^{2}$ structurel en (4).",
    "Projets non prod. et Mines prod. : nombres de projets non producteurs et de mines "
    "en production (éq.~\\eqref{eq:ols_loglog}) ; Statistique F : test de Wald de nullité "
    "des pentes, avec la même covariance ; F 1re étape : F partiel de l'instrument exclu ; "
    "Wu-Hausman (p) : p-valeur du test d'exogénéité de ln(DN).",
]
stargazer_PIB_Log.add_custom_notes(_notes_reg)
# Chemin complet du fichier
file_path = os.path.join(os.path.join(baseDir, "Tableau"), "comparaison_modeles.html")

# Enregistrement
with open(file_path, "w", encoding="utf-8") as f:
    f.write(stargazer_PIB_Log.render_html())

print("Fichier enregistré ici :")
print(file_path)

# Export LaTeX dans tab_dir — ajusté en \footnotesize pour tenir dans la largeur
file_path_tex = os.path.join(tab_dir, "comparaison_modeles.tex")
_latex_src = stargazer_PIB_Log.render_latex()
_latex_src = _notes_stargazer_sous_tableau(_latex_src)
_latex_src = _franciser_stargazer(_latex_src)
# Injecter \footnotesize avant \begin{tabular} pour réduire la taille
_latex_src = _latex_src.replace(
    r'\begin{tabular}',
    r'\footnotesize' + '\n' + r'\begin{tabular}'
)
_latex_src = _latex_src.replace(
    r'\end{tabular}',
    r'\end{tabular}'
)
# Injection du label pour permettre les renvois \ref{} dans Overleaf
_latex_src = _latex_src.replace(
    r'\end{table}',
    r'  \label{tab:comparaison_modeles}' + '\n' + r'\end{table}'
)
with open(file_path_tex, "w", encoding="utf-8") as f:
    f.write(_latex_src)
print("Fichier LaTeX enregistré ici :")
print(file_path_tex)



#% TABLEAU RÉGRESSION — TAUX DE CROISSANCE
###############################################################################
# Régression MCO sur le taux de croissance du PIB (Δlog)
###############################################################################

stargazer_PIB_Diff = Stargazer([MODEL_Diff_LOG_PIB_DN])
stargazer_PIB_Diff.title("Croissance du PIB du Nunavut et luminosité nocturne -- MCO")
stargazer_PIB_Diff.custom_columns(["MCO"], [1])
stargazer_PIB_Diff.rename_covariates({
    "const": "Constante",
    "Diff_Log_VIIRS_SUM_RESAMPL": "Δln(DN)",
})
stargazer_PIB_Diff.dependent_variable_name("Δln(PIB)")

# Export HTML
file_path_diff_html = os.path.join(tab_dir, "comparaison_modeles_croissance.html")
with open(file_path_diff_html, "w", encoding="utf-8") as f:
    f.write(stargazer_PIB_Diff.render_html())
print("Fichier HTML enregistré ici :")
print(file_path_diff_html)

# Export LaTeX
file_path_diff_tex = os.path.join(tab_dir, "comparaison_modeles_croissance.tex")
_latex_diff = stargazer_PIB_Diff.render_latex()
_latex_diff = _notes_stargazer_sous_tableau(_latex_diff)
_latex_diff = _franciser_stargazer(_latex_diff)
_latex_diff = _latex_diff.replace("Δ", "$\\Delta$")   # Δ (U+0394) en mode mathématique, comme tableau_forme_fonctionnelle
# Injection du label pour permettre les renvois \ref{} dans Overleaf
_latex_diff = _latex_diff.replace(
    r'\end{table}',
    r'  \label{tab:comparaison_modeles_croissance}' + '\n' + r'\end{table}'
)
with open(file_path_diff_tex, "w", encoding="utf-8") as f:
    f.write(_latex_diff)
print("Fichier LaTeX enregistré ici :")
print(file_path_diff_tex)

#%% TESTS DIAGNOSTIQUES
###############################################################################
# Tests diagnostiques sur le modèle MCO log-log à phases (MODEL_LOG_PIB_DN_PH),
# sur le modèle IV-2SLS diagnostique (MODEL_IV : instrument faible,
# Wu-Hausman, résidus) et sur les séries en niveaux (stationnarité, cointégration)
###############################################################################

import warnings
warnings.filterwarnings("ignore")

# ── Résidus OLS (MODEL_LOG_PIB_DN_PH) ────────────────────────────────────────
resid_ols  = MODEL_LOG_PIB_DN_PH.resid
exog_ols   = MODEL_LOG_PIB_DN_PH.model.exog   # matrice [const, Log_DN, n_mines_expl, n_mines_prod]
nobs_ols   = int(MODEL_LOG_PIB_DN_PH.nobs)

# ── Résidus IV (MODEL_IV, diagnostic) ────────────────────────────────────────
resid_iv   = MODEL_IV.resids.values
nobs_iv    = len(resid_iv)

rows = []   # liste de dict → DataFrame final

# ─────────────────────────────────────────────────────────────────────────────
# A)  TESTS SUR (MCO-HAC, maxlags=2)
# ─────────────────────────────────────────────────────────────────────────────

# 1. Normalité — Jarque-Bera
jb_stat, jb_pval, jb_skew, jb_kurt = jarque_bera(resid_ols)
rows.append({
    "Modèle"      : "MCO (log-log)",
    "Test"        : "Jarque-Bera (normalité)",
    "Statistique" : round(float(jb_stat), 4),
    "p-valeur"    : round(float(jb_pval), 4),
    "H0"          : "Résidus normaux",
    "Décision (5%)": "Rejet H0" if jb_pval < 0.05 else "Non-rejet H0"
})

# 2. Hétéroscédasticité — Breusch-Pagan
bp_lm, bp_pval, bp_fstat, bp_fpval = het_breuschpagan(resid_ols, exog_ols)
rows.append({
    "Modèle"      : "MCO (log-log)",
    "Test"        : "Breusch-Pagan (hétérosc.)",
    "Statistique" : round(float(bp_lm), 4),
    "p-valeur"    : round(float(bp_pval), 4),
    "H0"          : "Homoscédasticité",
    "Décision (5%)": "Rejet H0" if bp_pval < 0.05 else "Non-rejet H0"
})

# 3. Hétéroscédasticité — White
wh_lm, wh_pval, wh_fstat, wh_fpval = het_white(resid_ols, exog_ols)
rows.append({
    "Modèle"      : "MCO (log-log)",
    "Test"        : "White (hétérosc.)",
    "Statistique" : round(float(wh_lm), 4),
    "p-valeur"    : round(float(wh_pval), 4),
    "H0"          : "Homoscédasticité",
    "Décision (5%)": "Rejet H0" if wh_pval < 0.05 else "Non-rejet H0"
})

# 4. Autocorrélation — Durbin-Watson
dw_stat = durbin_watson(resid_ols)
rows.append({
    "Modèle"      : "MCO (log-log)",
    "Test"        : "Durbin-Watson (autocorr.)",
    "Statistique" : round(float(dw_stat), 4),
    "p-valeur"    : "n.d.",
    "H0"          : "Pas d'autocorr. (DW approx. 2)",
    "Décision (5%)": "Suspicion" if (dw_stat < 1.5 or dw_stat > 2.5) else "Non-rejet H0"
})

# 5. Autocorrélation — Breusch-Godfrey (lag 1)
bg_lm, bg_pval, bg_fstat, bg_fpval = acorr_breusch_godfrey(MODEL_LOG_PIB_DN_PH, nlags=1)
rows.append({
    "Modèle"      : "MCO (log-log)",
    "Test"        : "Breusch-Godfrey (autocorr., 1 retard)",
    "Statistique" : round(float(bg_lm), 4),
    "p-valeur"    : round(float(bg_pval), 4),
    "H0"          : "Pas d'autocorr.",
    "Décision (5%)": "Rejet H0" if bg_pval < 0.05 else "Non-rejet H0"
})

# 6. Multicolinéarité — VIF (Variance Inflation Factor)
from statsmodels.stats.outliers_influence import variance_inflation_factor
try:
    _X_vif = pd.DataFrame(exog_ols, columns=MODEL_LOG_PIB_DN_PH.model.exog_names)
    for _i, _col in enumerate(_X_vif.columns):
        if _col == "const":
            continue
        _vif = variance_inflation_factor(_X_vif.values, _i)
        if _vif > 10:
            _dec = "Multicolinéarité forte"
        elif _vif > 5:
            _dec = "À surveiller"
        else:
            _dec = "Pas de multicolinéarité"
        rows.append({
            "Modèle"      : "MCO (log-log)",
            "Test"        : f"VIF — {_LIB_COV_REG.get(_col, _col)}",
            "Statistique" : round(float(_vif), 4),
            "p-valeur"    : "n.d.",
            "H0"          : "Pas de multicolin. (VIF < 10)",
            "Décision (5%)": _dec
        })
except Exception as _e:
    rows.append({
        "Modèle"      : "MCO (log-log)",
        "Test"        : "VIF (multicolinéarité)",
        "Statistique" : "n.d.",
        "p-valeur"    : "n.d.",
        "H0"          : "Pas de multicolin. (VIF < 10)",
        "Décision (5%)": f"Échec : {_e}"
    })

# 7. Spécification — RESET de Ramsey
try:
    reset_res  = linear_reset(MODEL_LOG_PIB_DN_PH, power=2, use_f=True)
    reset_stat = float(reset_res.statistic)
    reset_pval = float(reset_res.pvalue)
except Exception:
    reset_stat, reset_pval = float("nan"), float("nan")
rows.append({
    "Modèle"      : "MCO (log-log)",
    "Test"        : "RESET Ramsey (spécification)",
    "Statistique" : round(reset_stat, 4),
    "p-valeur"    : round(reset_pval, 4) if not np.isnan(reset_pval) else "n.d.",
    "H0"          : "Pas de non-linéarité omise",
    "Décision (5%)": "Rejet H0" if (not np.isnan(reset_pval) and reset_pval < 0.05) else "Non-rejet H0"
})

# 7 bis. RESET de Ramsey ROBUSTE (HAC) — cohérent avec la covariance du modèle.
# NB : linear_reset(cov_type='HAC') est inutilisable dans statsmodels 0.14.x
# (bug : cov_kwargs non transmis -> KeyError 'maxlags'). On refait donc le
# test manuellement : régression augmentée en ŷ² + test de Wald HAC sur ŷ².
try:
    _exog_names_ph = MODEL_LOG_PIB_DN_PH.model.exog_names
    _X_aug_ph = pd.DataFrame(MODEL_LOG_PIB_DN_PH.model.exog, columns=_exog_names_ph)
    _X_aug_ph["fitted_sq"] = np.asarray(MODEL_LOG_PIB_DN_PH.fittedvalues) ** 2
    _m_aug_ph = sm.OLS(np.asarray(MODEL_LOG_PIB_DN_PH.model.endog), _X_aug_ph).fit(
        cov_type="HAC", cov_kwds={"maxlags": 2})
    _wald_reset = _m_aug_ph.wald_test("fitted_sq = 0", use_f=True, scalar=True)
    reset_hac_stat = float(_wald_reset.statistic)
    reset_hac_pval = float(_wald_reset.pvalue)
except Exception:
    reset_hac_stat, reset_hac_pval = float("nan"), float("nan")
rows.append({
    "Modèle"      : "MCO (log-log)",
    "Test"        : "RESET Ramsey robuste (Wald-HAC sur ŷ²)",
    "Statistique" : round(reset_hac_stat, 4) if not np.isnan(reset_hac_stat) else "n.d.",
    "p-valeur"    : round(reset_hac_pval, 4) if not np.isnan(reset_hac_pval) else "n.d.",
    "H0"          : "Pas de non-linéarité omise",
    "Décision (5%)": "Rejet H0" if (not np.isnan(reset_hac_pval) and reset_hac_pval < 0.05) else "Non-rejet H0"
})

# ─────────────────────────────────────────────────────────────────────────────
# A bis)  STATIONNARITÉ (ADF, KPSS) ET COINTÉGRATION (Engle-Granger)
# ─────────────────────────────────────────────────────────────────────────────
# Régression en NIVEAUX log-log sur T=20 : risque de régression fallacieuse si
# les séries sont I(1) sans cointégration. ADF (H0 : racine unitaire) et KPSS
# (H0 : stationnarité) sont complémentaires ; leur puissance est limitée à
# T=20 (maxlag=2). NB : la p-valeur du KPSS est bornée à [0.01 ; 0.10] par la
# table d'interpolation de statsmodels.
_ser_stat = {
    "ln(PIB)": pd.Series(np.asarray(MODEL_LOG_PIB_DN_PH.model.endog)),
    "ln(DN)":  pd.DataFrame(MODEL_LOG_PIB_DN_PH.model.exog,
                             columns=MODEL_LOG_PIB_DN_PH.model.exog_names
                             )["Log_VIIRS_SUM_RESAMPL"],
}
for _nom_s, _s_diag in _ser_stat.items():
    # ADF — H0 : racine unitaire (non stationnaire)
    try:
        _adf_stat, _adf_p, *_ = adfuller(_s_diag.dropna(), regression="c",
                                         maxlag=2, autolag="AIC")
        rows.append({
            "Modèle"      : "Séries (niveaux)",
            "Test"        : f"ADF — {_nom_s}",
            "Statistique" : round(float(_adf_stat), 4),
            "p-valeur"    : round(float(_adf_p), 4),
            "H0"          : "Racine unitaire (non stationnaire)",
            "Décision (5%)": "Rejet H0 (stationnaire)" if _adf_p < 0.05
                             else "Non-rejet H0 (I(1) possible)"
        })
    except Exception as _e:
        rows.append({"Modèle": "Séries (niveaux)", "Test": f"ADF — {_nom_s}",
                     "Statistique": "n.d.", "p-valeur": "n.d.",
                     "H0": "Racine unitaire (non stationnaire)",
                     "Décision (5%)": f"Échec : {_e}"})
    # KPSS — H0 : stationnarité (hypothèses inversées par rapport à l'ADF)
    try:
        _kpss_stat, _kpss_p, _kpss_lags, _kpss_crit = kpss(
            _s_diag.dropna(), regression="c", nlags="auto")
        rows.append({
            "Modèle"      : "Séries (niveaux)",
            "Test"        : f"KPSS — {_nom_s}",
            "Statistique" : round(float(_kpss_stat), 4),
            "p-valeur"    : round(float(_kpss_p), 4),
            "H0"          : "Stationnarité",
            "Décision (5%)": "Rejet H0 (non stationnaire)" if _kpss_p < 0.05
                             else "Non-rejet H0"
        })
    except Exception as _e:
        rows.append({"Modèle": "Séries (niveaux)", "Test": f"KPSS — {_nom_s}",
                     "Statistique": "n.d.", "p-valeur": "n.d.",
                     "H0": "Stationnarité",
                     "Décision (5%)": f"Échec : {_e}"})

# Cointégration Engle-Granger : ln(PIB) ~ ln(DN) (relation centrale du modèle)
# H0 : pas de cointégration. Un rejet valide la régression en niveaux même si
# les deux séries sont individuellement I(1).
try:
    _eg_t, _eg_p, _eg_crit = coint(_ser_stat["ln(PIB)"], _ser_stat["ln(DN)"],
                                   trend="c", maxlag=2, autolag="aic")
    rows.append({
        "Modèle"      : "Séries (niveaux)",
        "Test"        : "Engle-Granger — ln(PIB) ~ ln(DN)",
        "Statistique" : round(float(_eg_t), 4),
        "p-valeur"    : round(float(_eg_p), 4),
        "H0"          : "Pas de cointégration",
        "Décision (5%)": "Rejet H0 (cointégration)" if _eg_p < 0.05
                         else "Non-rejet H0"
    })
except Exception as _e:
    rows.append({"Modèle": "Séries (niveaux)", "Test": "Engle-Granger — ln(PIB) ~ ln(DN)",
                 "Statistique": "n.d.", "p-valeur": "n.d.",
                 "H0": "Pas de cointégration",
                 "Décision (5%)": f"Échec : {_e}"})

# ─────────────────────────────────────────────────────────────────────────────
# B)  TESTS SUR LE MODÈLE IV-2SLS (diagnostic : observabilité comme instrument)
# ─────────────────────────────────────────────────────────────────────────────

# 8. Instrument faible — F de première étape
fs_fstat, fs_fpval = float("nan"), float("nan")
try:
    # diagnostics : index = nom de l'endogène ; colonnes = stats
    # ('rsquared', 'partial.rsquared', 'shea.rsquared', 'f.stat', 'f.pval', ...)
    # 'f.stat' = F PARTIEL sur l'instrument exclu (test d'instrument faible),
    # à ne pas confondre avec le F GLOBAL de la 1re étape (tous régresseurs).
    fs_diag = MODEL_IV.first_stage.diagnostics
    _endog  = fs_diag.index[0]
    fs_fstat = float(fs_diag.loc[_endog, "f.stat"])
    fs_fpval = float(fs_diag.loc[_endog, "f.pval"])
except Exception:
    pass

# Repli : F PARTIEL de l'instrument exclu dans la 1re étape statsmodels
# = t² sur 'observabilite' (et NON le F global des 3 régresseurs, qui
# surestimerait fortement la force de l'instrument).
if np.isnan(fs_fstat):
    try:
        _tv_obs  = float(first_stage.tvalues["observabilite"])
        fs_fstat = _tv_obs ** 2
        fs_fpval = float(first_stage.pvalues["observabilite"])
    except Exception:
        pass

rows.append({
    "Modèle"      : "2SLS (log-log)",
    "Test"        : "F première étape (instrument faible)",
    "Statistique" : round(fs_fstat, 4) if not np.isnan(fs_fstat) else "n.d.",
    "p-valeur"    : round(fs_fpval, 4) if not np.isnan(fs_fpval) else "n.d.",
    "H0"          : "Coef. de l'instrument nul",
    "Décision (5%)": "Instrument fort" if (not np.isnan(fs_fstat) and fs_fstat >= 10) else "Instrument faible"
})

# 9. Endogénéité — Wu-Hausman (repli : test de Durbin, même famille)
# NB : avec un instrument faible (F 1re étape < 10), ce test n'a quasiment
# aucune puissance — un non-rejet ne « confirme » pas l'exogénéité.
try:
    wh_test  = MODEL_IV.wu_hausman()
    wh_s     = float(wh_test.stat)
    wh_p     = float(wh_test.pval)
except Exception:
    try:
        wh_test  = MODEL_IV.durbin()      # durbin_wu_hausman() n'existe pas
        wh_s     = float(wh_test.stat)
        wh_p     = float(wh_test.pval)
    except Exception:
        wh_s, wh_p = float("nan"), float("nan")
rows.append({
    "Modèle"      : "2SLS (log-log)",
    "Test"        : "Wu-Hausman (endogénéité)",
    "Statistique" : round(wh_s, 4) if not np.isnan(wh_s) else "n.d.",
    "p-valeur"    : round(wh_p, 4) if not np.isnan(wh_p) else "n.d.",
    "H0"          : "ln(DN) exogène",
    "Décision (5%)": "Rejet H0" if (not np.isnan(wh_p) and wh_p < 0.05) else "Non-rejet H0"
})

# 10. Normalité résidus IV — Jarque-Bera
jb_iv_stat, jb_iv_pval, _, _ = jarque_bera(resid_iv)
rows.append({
    "Modèle"      : "2SLS (log-log)",
    "Test"        : "Jarque-Bera (normalité résidus IV)",
    "Statistique" : round(float(jb_iv_stat), 4),
    "p-valeur"    : round(float(jb_iv_pval), 4),
    "H0"          : "Résidus normaux",
    "Décision (5%)": "Rejet H0" if jb_iv_pval < 0.05 else "Non-rejet H0"
})

# 11. Autocorrélation résidus IV — Durbin-Watson
dw_iv = durbin_watson(resid_iv)
rows.append({
    "Modèle"      : "2SLS (log-log)",
    "Test"        : "Durbin-Watson (autocorr. résidus IV)",
    "Statistique" : round(float(dw_iv), 4),
    "p-valeur"    : "n.d.",
    "H0"          : "Pas d'autocorr. (DW approx. 2)",
    "Décision (5%)": "Suspicion" if (dw_iv < 1.5 or dw_iv > 2.5) else "Non-rejet H0"
})

# ─────────────────────────────────────────────────────────────────────────────
# C)  TABLEAU FINAL
# ─────────────────────────────────────────────────────────────────────────────
TABLE_TESTS_DIAG = pd.DataFrame(rows)

print("\n" + "="*80)
print("TABLEAU DES TESTS DIAGNOSTIQUES — MODEL_LOG_PIB_DN_PH, MODEL_IV & SÉRIES EN NIVEAUX")
print("="*80)
print(TABLE_TESTS_DIAG.to_string(index=False))
print("="*80 + "\n")

# Export Excel
_path_tests = os.path.join(tab_dir, "tests_diagnostiques_modeles_log.xlsx")
with pd.ExcelWriter(_path_tests, engine="openpyxl") as _writer:
    TABLE_TESTS_DIAG.to_excel(_writer, sheet_name="Tests_Diag", index=False)
    _ws = _writer.sheets["Tests_Diag"]
    # Largeur automatique des colonnes
    for _col in _ws.columns:
        _max = max(len(str(_cell.value)) if _cell.value else 0 for _cell in _col)
        _ws.column_dimensions[_col[0].column_letter].width = min(_max + 4, 50)
print(f"Tableau tests diagnostiques enregistré : {_path_tests}")

# Export CSV (optionnel)
_path_tests_csv = os.path.join(tab_dir, "tests_diagnostiques_modeles_log.csv")
TABLE_TESTS_DIAG.to_csv(_path_tests_csv, index=False, sep=";", encoding="utf-8-sig")
print(f"CSV tests diagnostiques enregistré    : {_path_tests_csv}")

# Export LaTeX (ajusté en \footnotesize) : statistiques et p-valeurs à 4
# décimales en virgule décimale ({,}) ; les « n.d. » restent inchangés
_path_tests_tex = os.path.join(tab_dir, "tests_diagnostiques_modeles_log.tex")
_fmt_diag = lambda _v: _fmt_fr(_v, 4) if isinstance(_v, (int, float, np.floating)) else _v
_latex_tests = TABLE_TESTS_DIAG.to_latex(
    index=False,
    escape=True,
    formatters={"Statistique": _fmt_diag, "p-valeur": _fmt_diag},
    caption="Tests diagnostiques -- MCO log-log (phases), IV-2SLS et séries en niveaux",
    label="tab:tests_diag_modeles_log",
    column_format="l" * TABLE_TESTS_DIAG.shape[1],
)
_latex_tests = _latex_tests.replace(
    r'\begin{tabular}',
    r'\centering' + '\n' + r'\footnotesize' + '\n' + r'\begin{tabular}'
)
# Note sous le tableau (texte fixe)
_latex_tests = _latex_tests.replace(
    r'\end{tabular}',
    r'\end{tabular}' + '\n'
    + r'\begin{minipage}{\linewidth}\setstretch{1}\vspace{2pt}\footnotesize '
    r'\textit{Note :} n.d. : statistique sans p-valeur. ADF et KPSS avec constante seule. '
    r'La p-valeur du KPSS est bornée à $[0{,}01\,;\,0{,}10]$ (section~\ref{subsec:tests_statio}).'
    r'\end{minipage}'
)
with open(_path_tests_tex, "w", encoding="utf-8") as _f:
    _f.write(_latex_tests)
print(f"LaTeX tests diagnostiques enregistré  : {_path_tests_tex}")


#%% FORME FONCTIONNELLE — RÉPONSE AU TEST RESET
###############################################################################
# Réponse directe au rejet du RESET (p = 0.0062) sur le modèle MCO log-log
# de référence. HAC ne modifie que la covariance ; Huber et l'exclusion de
# 2009 traitent les observations influentes : aucun ne teste la FORME
# FONCTIONNELLE. On teste ici trois alternatives, dans l'ordre :
#   S1. terme quadratique en ln(DN) — la relation lumière/activité peut
#       saturer aux fortes intensités (ln(DN) centré avant élévation au
#       carré : le coefficient de ln(DN) reste l'effet marginal au point
#       moyen, donc comparable au β de référence) ;
#   S2. rupture aux mises en production (2015 : Mary River ; 2019 :
#       Meliadine) — test de Chow (tous coefficients) + modèle à rupture
#       partielle (constante et pente sur ln(DN)) ;
#   S3. spécification en taux de croissance (Δlog), qui traite en même
#       temps la non-stationnarité relevée par ADF/KPSS.
# Sortie : tableau comparatif AIC, BIC, RESET (F, p) et β̂(lnDN) par
# spécification + tests de Chow. NB : AIC/BIC ne sont comparables qu'entre
# spécifications partageant la même variable dépendante (niveaux) ; la
# spécification en croissance est rapportée pour information.
###############################################################################
from scipy.stats import f as _fdist_ff

# ── 0. Données de base (identiques à MODEL_LOG_PIB_DN_PH) ───────────────────
_y_ff = y_clean.copy()
_X_ff = X_clean.copy()
_annees_ff = DN_DONNEES_NUNAVUT_2005_2024.loc[data_model.index, "Annee"].astype(int)
_annees_ff = _annees_ff.loc[_X_ff.index]

_rows_ff = []

def _reset_p_ff(_m):
    try:
        _r = linear_reset(_m, power=2, use_f=True)
        return float(_r.statistic), float(_r.pvalue)
    except Exception:
        return np.nan, np.nan

def _add_spec_ff(nom, model, beta_lbl, beta_int_lbl=None, note=""):
    _fst, _pv = _reset_p_ff(model)
    _b  = float(model.params.get(beta_lbl, np.nan))
    _se = float(model.bse.get(beta_lbl, np.nan))
    _bp = (_b + float(model.params.get(beta_int_lbl, np.nan))) if beta_int_lbl else np.nan
    _rows_ff.append({
        "Spécification": nom,
        "beta_lnDN": _b, "se_HAC": _se, "beta_post": _bp,
        "RESET_F": _fst, "RESET_p": _pv,
        "AIC": float(model.aic), "BIC": float(model.bic),
        "n": int(model.nobs), "Note": note,
    })

# ── S0. Référence : niveaux log-log (modèle existant) ───────────────────────
_add_spec_ff("S0 — Référence (niveaux)", MODEL_LOG_PIB_DN_PH,
             "Log_VIIRS_SUM_RESAMPL", note="modèle du texte")

# ── S1. Terme quadratique en ln(DN), centré ─────────────────────────────────
_lnDN_moy = _X_ff["Log_VIIRS_SUM_RESAMPL"].mean()
_X_s1 = _X_ff.copy()
_X_s1["lnDN_c_sq"] = (_X_ff["Log_VIIRS_SUM_RESAMPL"] - _lnDN_moy) ** 2
MODEL_FF_QUAD = sm.OLS(_y_ff, _X_s1).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
_add_spec_ff("S1 — + ln(DN)² (centré)", MODEL_FF_QUAD,
             "Log_VIIRS_SUM_RESAMPL",
             note=f"coef quadr.={MODEL_FF_QUAD.params['lnDN_c_sq']:.3f} "
                  f"(p={MODEL_FF_QUAD.pvalues['lnDN_c_sq']:.3f})")

# ── S2. Ruptures 2015 et 2019 : test de Chow + modèle à rupture partielle ───
def _chow_ff(y, X, annees, cut):
    """Chow (rupture de TOUS les coefficients) à l'année `cut` (>= cut).

    Les degrés de liberté utilisent les RANGS EFFECTIFS des matrices de
    régresseurs : dans le régime post-rupture, n_mines_exploration +
    n_mines_production est constant (= 5 projets recensés), donc colinéaire
    avec la constante — le sous-modèle post n'identifie que 3 paramètres.
    q = r1 + r2 - r_pool restrictions identifiées ; df2 = n - (r1 + r2).
    (Équivalent au test F du modèle entièrement interagi.)
    """
    _mask = (annees >= cut)
    m_pool = sm.OLS(y, X).fit()
    m_1 = sm.OLS(y[~_mask], X[~_mask]).fit()
    m_2 = sm.OLS(y[_mask],  X[_mask]).fit()
    _r1 = np.linalg.matrix_rank(np.asarray(X[~_mask], dtype=float))
    _r2 = np.linalg.matrix_rank(np.asarray(X[_mask],  dtype=float))
    _rp = np.linalg.matrix_rank(np.asarray(X,         dtype=float))
    _q   = _r1 + _r2 - _rp
    _df2 = len(y) - (_r1 + _r2)
    F = ((m_pool.ssr - m_1.ssr - m_2.ssr) / _q) / ((m_1.ssr + m_2.ssr) / _df2)
    p = float(1 - _fdist_ff.cdf(F, _q, _df2))
    return float(F), p, int((~_mask).sum()), int(_mask.sum()), int(_q), int(_df2)

CHOW_FF = {}
for _cut in (2015, 2019):
    _Fc, _pc, _n1, _n2, _qc, _d2c = _chow_ff(_y_ff, _X_ff, _annees_ff, _cut)
    CHOW_FF[_cut] = {"F": _Fc, "p": _pc, "n_avant": _n1, "n_apres": _n2,
                     "q": _qc, "df2": _d2c}

def _spec_rupture_ff(cut):
    _D = (_annees_ff >= cut).astype(float)
    _Xb = _X_ff.copy()
    _Xb[f"D_{cut}"] = _D.values
    _Xb[f"D{cut}_x_lnDN"] = _D.values * _X_ff["Log_VIIRS_SUM_RESAMPL"].values
    return sm.OLS(_y_ff, _Xb).fit(cov_type="HAC", cov_kwds={"maxlags": 2})

MODEL_FF_BRK15 = _spec_rupture_ff(2015)
_add_spec_ff("S2a — Rupture 2015 (constante + pente)", MODEL_FF_BRK15,
             "Log_VIIRS_SUM_RESAMPL", beta_int_lbl="D2015_x_lnDN",
             note=f"Chow 2015 : F={CHOW_FF[2015]['F']:.2f}, p={CHOW_FF[2015]['p']:.3f}")
MODEL_FF_BRK19 = _spec_rupture_ff(2019)
_add_spec_ff("S2b — Rupture 2019 (constante + pente)", MODEL_FF_BRK19,
             "Log_VIIRS_SUM_RESAMPL", beta_int_lbl="D2019_x_lnDN",
             note=f"Chow 2019 : F={CHOW_FF[2019]['F']:.2f}, p={CHOW_FF[2019]['p']:.3f} "
                  f"(n après rupture = {CHOW_FF[2019]['n_apres']})")

# ── S3. Taux de croissance (Δlog), mêmes contrôles différenciés ─────────────
_ord_ff = _annees_ff.sort_values().index
_ys_ff  = _y_ff.loc[_ord_ff]
_Xs_ff  = _X_ff.loc[_ord_ff, ["Log_VIIRS_SUM_RESAMPL",
                              "n_mines_exploration", "n_mines_production"]]
_dd_ff = pd.concat(
    [_ys_ff.diff().rename("dLog_PIB"), _Xs_ff.diff().add_prefix("d_")],
    axis=1
).dropna()
_X_s3 = sm.add_constant(_dd_ff[["d_Log_VIIRS_SUM_RESAMPL",
                                "d_n_mines_exploration", "d_n_mines_production"]],
                        has_constant="add")
MODEL_FF_DIFF = sm.OLS(_dd_ff["dLog_PIB"], _X_s3).fit(
    cov_type="HAC", cov_kwds={"maxlags": 2})
_add_spec_ff("S3 — Croissance (Δlog)", MODEL_FF_DIFF,
             "d_Log_VIIRS_SUM_RESAMPL",
             note="var. dépendante différente : AIC/BIC non comparables")

# ── Tableau comparatif ──────────────────────────────────────────────────────
TABLE_FORME_FONCT = pd.DataFrame(_rows_ff)

print("\n" + "=" * 100)
print("  FORME FONCTIONNELLE — RÉPONSE AU TEST RESET (rejet à p=0.0062 sur S0)")
print("=" * 100)
print(TABLE_FORME_FONCT[["Spécification", "beta_lnDN", "se_HAC", "beta_post",
                         "RESET_F", "RESET_p", "AIC", "BIC", "n"]]
      .to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
print("\n  Tests de Chow (rupture de tous les coefficients, df par rangs effectifs) :")
for _cut, _c in CHOW_FF.items():
    print(f"    {_cut} : F({_c['q']}, {_c['df2']}) = {_c['F']:.3f}  p = {_c['p']:.4f}  "
          f"(n avant = {_c['n_avant']}, n après = {_c['n_apres']})")

# Verdict automatique : stabilité de beta et statut du RESET
_betas_ff = TABLE_FORME_FONCT["beta_lnDN"]
_b0_ff    = float(_betas_ff.iloc[0])
_ecart_max_ff = float((100 * (_betas_ff - _b0_ff).abs() / abs(_b0_ff)).max())
_specs_ok_ff  = TABLE_FORME_FONCT.loc[TABLE_FORME_FONCT["RESET_p"] >= 0.05,
                                      "Spécification"].tolist()
_betas_niv_ff = TABLE_FORME_FONCT.loc[
    ~TABLE_FORME_FONCT["Spécification"].str.startswith("S3"), "beta_lnDN"]
print(f"\n  β̂(lnDN) : min = {_betas_ff.min():.3f}  max = {_betas_ff.max():.3f}  "
      f"écart max vs S0 = {_ecart_max_ff:.1f} %")
print(f"  β̂(lnDN) — spécifications en NIVEAUX seulement : "
      f"[{_betas_niv_ff.min():.3f} ; {_betas_niv_ff.max():.3f}] "
      f"(l'écart global est dominé par S3, élasticité de court terme)")
if _specs_ok_ff:
    print(f"  Spécifications passant le RESET (p >= 0.05) : {', '.join(_specs_ok_ff)}")
else:
    print("  ⚠ AUCUNE spécification simple ne passe le RESET : reclasser le "
          "modèle territorial comme DESCRIPTIF (clé d'allocation) et non structurel.")
print("=" * 100)

# ── Export Excel ────────────────────────────────────────────────────────────
_path_ff_xl = os.path.join(tab_dir, "tableau_forme_fonctionnelle.xlsx")
with pd.ExcelWriter(_path_ff_xl, engine="openpyxl") as _xl_ff:
    TABLE_FORME_FONCT.to_excel(_xl_ff, sheet_name="Specifications", index=False)
    pd.DataFrame(CHOW_FF).T.reset_index(names="Rupture").to_excel(
        _xl_ff, sheet_name="Tests_Chow", index=False)
print(f"  ✔ Excel forme fonctionnelle exporté : {_path_ff_xl}")

# ── Export LaTeX ────────────────────────────────────────────────────────────
_path_ff_tex = os.path.join(tab_dir, "tableau_forme_fonctionnelle.tex")
# Tests de Chow : ddl écrits une seule fois quand ils sont communs aux ruptures
_chow_txt_ff, _ddl_prec_ff = [], None
for _cut, _c in CHOW_FF.items():
    _ddl_ff = (_c['q'], _c['df2'])
    _chow_txt_ff.append(
        ("" if _ddl_ff == _ddl_prec_ff else f"F({_c['q']}~;~{_c['df2']}) : ")
        + f"{_fmt_fr(_c['F'], 2)} en {_cut} ($p$~=~{_fmt_fr(_c['p'], 3)})")
    _ddl_prec_ff = _ddl_ff
_note_ff = (
    "$\\smash[t]{\\hat\\beta}_{\\ln DN}$ : coefficient de $\\ln(DN)$ (S1 : effet marginal au point moyen ; "
    "S2a et S2b : pente avant la rupture ; S3 : coefficient de $\\Delta\\ln(DN)$) ; "
    "é.-t. : erreur-type HAC (Newey-West, 2 retards) ; "
    "$\\hat\\beta$ post : pente après la rupture. "
    "AIC et BIC de S3 non comparables aux autres. "
    "Test de Chow, " + " et ".join(_chow_txt_ff) + "."
)
with open(_path_ff_tex, "w", encoding="utf-8") as _f_ff:
    _f_ff.write("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n")
    _f_ff.write("\\caption{Forme fonctionnelle --- réponse au test RESET : "
                "spécifications alternatives du modèle territorial}\n")
    _f_ff.write("\\label{tab:forme_fonctionnelle}\n")
    _f_ff.write("\\begin{tabular}{lrrrrrrr}\n\\hline\\hline\n")
    _f_ff.write("Spécification\\rule{0pt}{\\dimexpr\\ht\\strutbox+1.5pt\\relax} & $\\hat\\beta_{\\ln DN}$ & é.-t. & "
                "$\\hat\\beta$ post & RESET $p$ & AIC & BIC & $n$ \\\\\n\\hline\n")
    # Libellés compatibles pdflatex : Δ (U+0394) et ² (U+00B2) ne sont pas
    # définis en mode texte — on les passe en mode mathématique.
    _lbl_tex_ff = {
        "S1 — + ln(DN)² (centré)": "S1 --- + $\\ln(DN)^2$ (centré)",
        "S3 — Croissance (Δlog)":  "S3 --- Croissance ($\\Delta\\log$)",
    }
    for _, _r_ff in TABLE_FORME_FONCT.iterrows():
        _bp_txt = _fmt_fr(_r_ff["beta_post"], 3)   # « --- » si NaN, comme avant
        _f_ff.write(
            f"{_lbl_tex_ff.get(_r_ff['Spécification'], _r_ff['Spécification'])} & "
            f"{_fmt_fr(_r_ff['beta_lnDN'], 3)} & "
            f"{_fmt_fr(_r_ff['se_HAC'], 3)} & {_bp_txt} & {_fmt_fr(_r_ff['RESET_p'], 4)} & "
            f"{_fmt_fr(_r_ff['AIC'], 1)} & {_fmt_fr(_r_ff['BIC'], 1)} & {_r_ff['n']} \\\\\n"
        )
    _f_ff.write("\\hline\\hline\n\\end{tabular}\n")
    _f_ff.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize "
                "\\textit{Note :} " + _note_ff + "\\end{minipage}\n")
    _f_ff.write("\\end{table}\n")
print(f"  ✔ LaTeX forme fonctionnelle exporté : {_path_ff_tex}")


#%% RACINES UNITAIRES — TABLEAU COMPLET (ADF ET KPSS, TOUTES SÉRIES)
###############################################################################
# Tableau exhaustif des tests de racine unitaire sur les séries du modèle :
#   ln(PIB_EN), ln(VAEMP), ln(DN), ln(couverture nuageuse)
#   + variables de comptage (n_mines_exploration / production) testées en
#     NIVEAU (séries en escalier avec zéros : pas de log ; lecture indicative).
# Pour chaque série × {constante 'c' ; constante + tendance 'ct'} :
#   ADF  : retards sélectionnés par AIC parmi 0..4 (règle adaptée à T=20),
#          statistique, valeur critique à 5 %, p-valeur (H0 : racine unitaire);
#   KPSS : retards automatiques (Hobijn et al.), statistique, VC 5 %,
#          p-valeur (H0 : stationnarité ; p bornée à [0.01 ; 0.10] par la
#          table d'interpolation de statsmodels).
# Fenêtre : 2005-2024 (échantillon d'estimation) ; n effectif par série.
###############################################################################

_RU_MAXLAG = 4   # sélection AIC parmi 0..4 retards (T = 20)

# ── 1. Assemblage des séries sur la fenêtre 2005-2024 ───────────────────────
_ru_base = DN_DONNEES_NUNAVUT_2005_2024[["Annee", "PIB_EN",
                                         "VIIRS_SUM_RESAMPL"]].copy()

# VAEMP (VAOA + VAF + SAMP) : agrégat réparti par les modèles d'allocation et
# cible de calibration du Score. VAEM (VAOA + VAF) ne sert dans aucun modèle et
# vaut 0 en 2009 : le log y est indéfini et dropna recollerait 2008 à 2010.
_vaem_col_ru = next((c for c in ["VAEMP_EN", "VAEM_EN"]
                     if c in DN_DONNEES_NUNAVUT_2005_2024.columns), None)
if _vaem_col_ru is not None:
    _ru_base[_vaem_col_ru] = DN_DONNEES_NUNAVUT_2005_2024[_vaem_col_ru].values

_ru_base = _ru_base.merge(
    table_MCO[["Annee", "n_mines_exploration", "n_mines_production"]],
    on="Annee", how="left")
# ⚠ Source météo : la colonne "cloud_cover" du fichier
# cloud_cover_nunavut_annuel.csv (cover_total) est MAL ÉTIQUETÉE — elle est
# strictement identique à l'observabilité (ratio 1.0 toutes années). La vraie
# couverture nuageuse (~0.80) est la colonne "cloud_cover" du fichier
# instrument_composite (corr = -0.48 avec l'observabilité). On prend donc
# les deux séries dans instrument_composite.
_ru_base = _ru_base.merge(
    instrument_composite[["Annee", "cloud_cover", "observabilite"]],
    on="Annee", how="left")

def _ln_pos_ru(_s):
    _s = pd.to_numeric(_s, errors="coerce")
    return np.log(_s.where(_s > 0))

_series_ru = {"ln(PIB)": _ln_pos_ru(_ru_base["PIB_EN"])}
if _vaem_col_ru is not None:
    _series_ru[f"ln({_vaem_col_ru.replace('_EN', '')})"] = _ln_pos_ru(_ru_base[_vaem_col_ru])
_series_ru["ln(DN)"]               = _ln_pos_ru(_ru_base["VIIRS_SUM_RESAMPL"])
_series_ru["ln(couv. nuageuse)"]   = _ln_pos_ru(_ru_base["cloud_cover"])
_series_ru["ln(observabilité)"]    = _ln_pos_ru(_ru_base["observabilite"])
_series_ru["Projets non producteurs (niveau)"] = pd.to_numeric(
    _ru_base["n_mines_exploration"], errors="coerce")
_series_ru["Mines en production (niveau)"]  = pd.to_numeric(
    _ru_base["n_mines_production"],  errors="coerce")

# ── 2. Tests ADF et KPSS, deux spécifications déterministes ─────────────────
_rows_ru = []
for _nom_ru, _s_ru in _series_ru.items():
    _sv_ru = _s_ru.dropna()
    for _spec_ru, _spec_lbl_ru in [("c", "constante"),
                                   ("ct", "constante + tendance")]:
        _row_ru = {"Série": _nom_ru, "Spécification": _spec_lbl_ru,
                   "n": int(len(_sv_ru))}
        try:
            _adf_ru = adfuller(_sv_ru, regression=_spec_ru,
                               maxlag=_RU_MAXLAG, autolag="AIC")
            _row_ru.update({
                "ADF_retards": int(_adf_ru[2]),
                "ADF_regle":   "AIC",
                "ADF_stat":    float(_adf_ru[0]),
                "ADF_vc5":     float(_adf_ru[4]["5%"]),
                "ADF_p":       float(_adf_ru[1]),
            })
        except Exception as _e_ru:
            _row_ru.update({"ADF_retards": np.nan, "ADF_regle": f"échec ({_e_ru})",
                            "ADF_stat": np.nan, "ADF_vc5": np.nan, "ADF_p": np.nan})
        try:
            _kpss_ru = kpss(_sv_ru, regression=_spec_ru, nlags="auto")
            _row_ru.update({
                "KPSS_retards": int(_kpss_ru[2]),
                "KPSS_regle":   "auto",
                "KPSS_stat":    float(_kpss_ru[0]),
                "KPSS_vc5":     float(_kpss_ru[3]["5%"]),
                "KPSS_p":       float(_kpss_ru[1]),
            })
        except Exception as _e_ru:
            _row_ru.update({"KPSS_retards": np.nan, "KPSS_regle": f"échec ({_e_ru})",
                            "KPSS_stat": np.nan, "KPSS_vc5": np.nan, "KPSS_p": np.nan})
        _rows_ru.append(_row_ru)

TABLE_RACINES_UNITAIRES = pd.DataFrame(_rows_ru)

print("\n" + "=" * 108)
print("  RACINES UNITAIRES — ADF ET KPSS, TOUTES SÉRIES (fenêtre 2005-2024)")
print("=" * 108)
print(TABLE_RACINES_UNITAIRES[
    ["Série", "Spécification", "n", "ADF_retards", "ADF_stat", "ADF_vc5", "ADF_p",
     "KPSS_retards", "KPSS_stat", "KPSS_vc5", "KPSS_p"]
].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

# Synthèse I(1) sur la spécification 'constante'
print("\n  Synthèse (spéc. constante) — évidence I(1) si ADF p>=0.05 ET KPSS p<0.05 :")
for _nom_ru in _series_ru:
    _r_c = TABLE_RACINES_UNITAIRES[
        (TABLE_RACINES_UNITAIRES["Série"] == _nom_ru)
        & (TABLE_RACINES_UNITAIRES["Spécification"] == "constante")].iloc[0]
    if pd.isna(_r_c["ADF_p"]) or pd.isna(_r_c["KPSS_p"]):
        _verd_ru = "n.d."
    elif _r_c["ADF_p"] >= 0.05 and _r_c["KPSS_p"] < 0.05:
        _verd_ru = "I(1) — les deux tests concordent"
    elif _r_c["ADF_p"] < 0.05 and _r_c["KPSS_p"] >= 0.05:
        _verd_ru = "I(0) — les deux tests concordent"
    else:
        _verd_ru = "ambigu (tests discordants)"
    print(f"    {_nom_ru:32s}: {_verd_ru}")
print("=" * 108)

# ── 3. Export Excel ─────────────────────────────────────────────────────────
_path_ru_xl = os.path.join(tab_dir, "tableau_racines_unitaires.xlsx")
TABLE_RACINES_UNITAIRES.to_excel(_path_ru_xl, index=False)
print(f"  ✔ Excel racines unitaires exporté : {_path_ru_xl}")

# ── 4. Export LaTeX (deux panneaux : A = ADF, B = KPSS) ─────────────────────
def _tex_esc_ru(s):
    return str(s).replace("_", "\\_")

_path_ru_tex = os.path.join(tab_dir, "tableau_racines_unitaires.tex")
with open(_path_ru_tex, "w", encoding="utf-8") as _f_ru:
    _f_ru.write("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n")
    _f_ru.write("\\caption{Tests de racine unitaire --- ADF et KPSS, "
                "toutes les s\\'eries du mod\\`ele (fen\\^etre 2005--2024)}\n")
    _f_ru.write("\\label{tab:racines_unitaires}\n")
    # Panneau A — ADF
    _f_ru.write("\\begin{tabular}{llrrrrr}\n\\hline\\hline\n")
    _f_ru.write("\\multicolumn{7}{l}{\\textbf{Panneau A --- ADF "
                "(H$_0$ : racine unitaire)}} \\\\\n\\hline\n")
    _f_ru.write("S\\'erie & Sp\\'ecification & Retards (r\\`egle) & "
                "Statistique & VC 5\\,\\% & $p$ & $n$ \\\\\n\\hline\n")
    for _, _r_ru in TABLE_RACINES_UNITAIRES.iterrows():
        _lag_txt = ("---" if pd.isna(_r_ru["ADF_retards"])
                    else f"{int(_r_ru['ADF_retards'])} ({_r_ru['ADF_regle']})")
        _f_ru.write(
            f"{_tex_esc_ru(_r_ru['Série'])} & {_r_ru['Spécification']} & "
            f"{_lag_txt} & {_fmt_fr(_r_ru['ADF_stat'], 3)} & {_fmt_fr(_r_ru['ADF_vc5'], 3)} & "
            f"{_fmt_fr(_r_ru['ADF_p'], 4)} & {int(_r_ru['n'])} \\\\\n"
        )
    # Panneau B — KPSS, dans le même tableau : même largeur que le panneau A, un seul filet entre eux
    _f_ru.write("\\hline\n")
    _f_ru.write("\\multicolumn{7}{l}{\\textbf{Panneau B --- KPSS "
                "(H$_0$ : stationnarit\\'e)}} \\\\\n\\hline\n")
    _f_ru.write("S\\'erie & Sp\\'ecification & Retards (r\\`egle) & "
                "Statistique & VC 5\\,\\% & $p$ & $n$ \\\\\n\\hline\n")
    for _, _r_ru in TABLE_RACINES_UNITAIRES.iterrows():
        _lag_txt = ("---" if pd.isna(_r_ru["KPSS_retards"])
                    else f"{int(_r_ru['KPSS_retards'])} ({_r_ru['KPSS_regle']})")
        _f_ru.write(
            f"{_tex_esc_ru(_r_ru['Série'])} & {_r_ru['Spécification']} & "
            f"{_lag_txt} & {_fmt_fr(_r_ru['KPSS_stat'], 3)} & {_fmt_fr(_r_ru['KPSS_vc5'], 3)} & "
            f"{_fmt_fr(_r_ru['KPSS_p'], 4)} & {int(_r_ru['n'])} \\\\\n"
        )
    _f_ru.write("\\hline\\hline\n\\end{tabular}\n")
    _f_ru.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize \\textit{Note :} "
                "VC 5\\,\\% : valeur critique à 5\\,\\% ; auto : nombre de retards "
                "choisi automatiquement. La p-valeur du KPSS est bornée à "
                "$[0{,}01\\,;\\,0{,}10]$ (section~\\ref{subsec:tests_statio}).\\end{minipage}\n")
    _f_ru.write("\\end{table}\n")
print(f"  ✔ LaTeX racines unitaires exporté : {_path_ru_tex}")


#%% CALCUL VAEMP CORRIGER
# ============================================================
# TABLEAU DN MINING — sommes annuelles toutes mines
# ============================================================
somme_annuelle_totale = (
    DMSP_VIIRS_MINE_VILLE_2000_2024
    .groupby('Annee')['VIIRS_SUM_RESAMPL']
    .sum()
    .reset_index()
)
somme_annuelle_totale.columns = ['Annee', 'VIIRS_SUM_RESAMPL_MINING']

TABLEAU_DN_MINING = somme_annuelle_totale[
    (somme_annuelle_totale['Annee'] >= 2005) &
    (somme_annuelle_totale['Annee'] <= 2024)
].copy().sort_values('Annee').reset_index(drop=True)

print("Sommes annuelles totales VIIRS (2005-2024):")
print(TABLEAU_DN_MINING)

# Log et Diff_Log
TABLEAU_DN_MINING['Log_VIIRS_SUM_RESAMPL_MINING'] = np.log(
    TABLEAU_DN_MINING['VIIRS_SUM_RESAMPL_MINING'].replace(0, np.nan)
)

TABLEAU_DN_MINING['Diff_Log_VIIRS_SUM_RESAMPL_MINING'] = (
    TABLEAU_DN_MINING['Log_VIIRS_SUM_RESAMPL_MINING'].diff()
)

# ============================================================
# RÉGRESSIONS — VAEMP
# ============================================================

# Différences logarithmiques
Diff_Log_vaemp_of  = DN_DONNEES_NUNAVUT_2005_2024["Diff_Log_VAEMP_EN"]
Diff_Log_mining    = TABLEAU_DN_MINING["Diff_Log_VIIRS_SUM_RESAMPL_MINING"]
mask_v             = Diff_Log_vaemp_of.notna() & Diff_Log_mining.notna()
model_VAEMP_diff   = sm.OLS(
    Diff_Log_vaemp_of[mask_v],
    sm.add_constant(Diff_Log_mining[mask_v])
).fit(cov_type='HC3')
print(model_VAEMP_diff.summary())

# Niveaux logarithmiques
Log_vaemp_of        = DN_DONNEES_NUNAVUT_2005_2024["Log_VAEMP_EN"]
Log_mining_v        = TABLEAU_DN_MINING["Log_VIIRS_SUM_RESAMPL_MINING"]
mask_lv             = Log_vaemp_of.notna() & Log_mining_v.notna()
model_VAEMP_niveaux = sm.OLS(
    Log_vaemp_of[mask_lv],
    sm.add_constant(Log_mining_v[mask_lv])
).fit(cov_type='HC3')
print(model_VAEMP_niveaux.summary())

# ============================================================
# ÉQUATION 2 — Taux de croissance révisé VAEMP
# ============================================================
TABLEAU_DN_MINING['g_revisee_VAEMP'] = (
    rho * DN_DONNEES_NUNAVUT_2005_2024['Diff_Log_VAEMP_EN'].values
    + (1 - rho) * alpha
    * TABLEAU_DN_MINING['Diff_Log_VIIRS_SUM_RESAMPL_MINING']
)
#TABLEAU_DN_MINING['Log_VAEMP_CALCULER'] = (
#    rho * DN_DONNEES_NUNAVUT_2005_2024['Log_VAEMP_EN'].values
#    + (1 - rho) * 0.6
#    * TABLEAU_DN_MINING['Log_VIIRS_SUM_RESAMPL_MINING']
#)
#TABLEAU_DN_MINING['VAEMP_CALCULER'] = np.exp(TABLEAU_DN_MINING['Log_VAEMP_CALCULER'])
# ============================================================
# VALEUR DE BASE — année 2024 (même méthode que Modele Chen)
# base = valeur directe VAEMP_EN pour 2024 (pas équation 25)
# ============================================================
base_year_vaemp = 2024

base_vaemp = DN_DONNEES_NUNAVUT_2005_2024.loc[
    DN_DONNEES_NUNAVUT_2005_2024['Annee'] == base_year_vaemp, 'VAEMP_EN'
].values[0]

TABLEAU_DN_MINING['VAEMP_CORRIGE'] = np.nan
TABLEAU_DN_MINING.loc[
    TABLEAU_DN_MINING['Annee'] == base_year_vaemp, 'VAEMP_CORRIGE'
] = base_vaemp

print(f"\nVAEMP_CORRIGE de base {base_year_vaemp} : {base_vaemp:,.0f}")



# ============================================================
# ÉQUATION 21 — Reconstruction rétrospective (même forme que l'éq. 3.27)
# VAEMP_t = VAEMP_{t+1} * exp(-g_{t+1})   si VIIRS_t != 0
# VAEMP_t = 0                             si VIIRS_t == 0
# (taux log en différence arrière -> facteur daté t+1, inverse exp(-g))
# ============================================================
for i in range(len(TABLEAU_DN_MINING) - 1, -1, -1):

    annee_t = TABLEAU_DN_MINING.loc[i, 'Annee']

    if annee_t == base_year_vaemp:
        continue

    # Condition DN=0 pendant la boucle
    viirs_t = TABLEAU_DN_MINING.loc[i, 'VIIRS_SUM_RESAMPL_MINING']
    if pd.isna(viirs_t) or viirs_t == 0:
        TABLEAU_DN_MINING.loc[i, 'VAEMP_CORRIGE'] = 0
        continue

    # Trouver t+1
    next_idx = TABLEAU_DN_MINING[
        TABLEAU_DN_MINING['Annee'] == annee_t + 1
    ].index

    if len(next_idx) == 0:
        TABLEAU_DN_MINING.loc[i, 'VAEMP_CORRIGE'] = 0
        continue

    next_idx   = next_idx[0]
    vaemp_next = TABLEAU_DN_MINING.loc[next_idx, 'VAEMP_CORRIGE']
    g_next     = TABLEAU_DN_MINING.loc[next_idx, 'g_revisee_VAEMP']  # taux t -> t+1

    if pd.isna(vaemp_next) or pd.isna(g_next):
        TABLEAU_DN_MINING.loc[i, 'VAEMP_CORRIGE'] = 0
        continue

    # Équation 21 : VAEMP_t = VAEMP_{t+1} * exp(-g_{t+1})
    TABLEAU_DN_MINING.loc[i, 'VAEMP_CORRIGE'] = (
        vaemp_next * np.exp(-g_next)
    )

# ============================================================
# COLONNES DÉRIVÉES
# ============================================================
TABLEAU_DN_MINING['Log_VAEMP_CORRIGE'] = np.log(
    TABLEAU_DN_MINING['VAEMP_CORRIGE'].replace(0, np.nan)
)
TABLEAU_DN_MINING['Diff_VAEMP_CORRIGE'] = (
    TABLEAU_DN_MINING['VAEMP_CORRIGE'].diff()
)
TABLEAU_DN_MINING['Diff_Log_VAEMP_CORRIGE'] = (
    TABLEAU_DN_MINING['Log_VAEMP_CORRIGE'].diff()
)

# ============================================================
# VÉRIFICATION
# ============================================================
print(
    TABLEAU_DN_MINING[[
        'Annee',
        'VIIRS_SUM_RESAMPL_MINING',
        'g_revisee_VAEMP',
        'VAEMP_CORRIGE'
    ]].to_string()
)
#%% CALCUL SAM CORRIGER
# ============================================================
# RÉGRESSIONS — SAMP
# ============================================================

# Différences logarithmiques
Diff_Log_samp_of  = DN_DONNEES_NUNAVUT_2005_2024["Diff_Log_SAMP_EN"]
Diff_Log_mining_s = TABLEAU_DN_MINING["Diff_Log_VIIRS_SUM_RESAMPL_MINING"]
mask_s            = Diff_Log_samp_of.notna() & Diff_Log_mining_s.notna()
model_SAMP_diff   = sm.OLS(
    Diff_Log_samp_of[mask_s],
    sm.add_constant(Diff_Log_mining_s[mask_s])
).fit(cov_type='HC3')
print(model_SAMP_diff.summary())

# Niveaux logarithmiques
Log_samp_of        = DN_DONNEES_NUNAVUT_2005_2024["Log_SAMP_EN"]
Log_mining_s       = TABLEAU_DN_MINING["Log_VIIRS_SUM_RESAMPL_MINING"]
mask_ls            = Log_samp_of.notna() & Log_mining_s.notna()
model_SAMP_niveaux = sm.OLS(
    Log_samp_of[mask_ls],
    sm.add_constant(Log_mining_s[mask_ls])
).fit(cov_type='HC3')
print(model_SAMP_niveaux.summary())

# ============================================================
# ÉQUATION 2 — Taux de croissance révisé SAMP
# ============================================================
TABLEAU_DN_MINING['g_revisee_SAMP'] = (
    rho * DN_DONNEES_NUNAVUT_2005_2024['Diff_Log_SAMP_EN'].values
    + (1 - rho) * alpha
    * TABLEAU_DN_MINING['Diff_Log_VIIRS_SUM_RESAMPL_MINING']
)

# ============================================================
# VALEUR DE BASE — année 2024 (même méthode que Modele Chen)
# base = valeur directe SAMP_EN pour 2024 (pas équation 25)
# ============================================================
base_year_samp = 2024

base_samp = DN_DONNEES_NUNAVUT_2005_2024.loc[
    DN_DONNEES_NUNAVUT_2005_2024['Annee'] == base_year_samp, 'SAMP_EN'
].values[0]

TABLEAU_DN_MINING['SAMP_CORRIGE'] = np.nan
TABLEAU_DN_MINING.loc[
    TABLEAU_DN_MINING['Annee'] == base_year_samp, 'SAMP_CORRIGE'
] = base_samp

print(f"\nSAMP_CORRIGE de base {base_year_samp} : {base_samp:,.0f}")

# ============================================================
# ÉQUATION 21 — Reconstruction rétrospective (même forme que l'éq. 3.27)
# SAMP_t = SAMP_{t+1} * exp(-g_{t+1})   si VIIRS_t != 0
# SAMP_t = 0                            si VIIRS_t == 0
# (taux log en différence arrière -> facteur daté t+1, inverse exp(-g))
# ============================================================
for i in range(len(TABLEAU_DN_MINING) - 1, -1, -1):

    annee_t = TABLEAU_DN_MINING.loc[i, 'Annee']

    if annee_t == base_year_samp:
        continue

    # Condition DN=0 pendant la boucle
    viirs_t = TABLEAU_DN_MINING.loc[i, 'VIIRS_SUM_RESAMPL_MINING']
    if pd.isna(viirs_t) or viirs_t == 0:
        TABLEAU_DN_MINING.loc[i, 'SAMP_CORRIGE'] = 0
        continue

    # Trouver t+1
    next_idx = TABLEAU_DN_MINING[
        TABLEAU_DN_MINING['Annee'] == annee_t + 1
    ].index

    if len(next_idx) == 0:
        TABLEAU_DN_MINING.loc[i, 'SAMP_CORRIGE'] = 0
        continue

    next_idx  = next_idx[0]
    samp_next = TABLEAU_DN_MINING.loc[next_idx, 'SAMP_CORRIGE']
    g_next    = TABLEAU_DN_MINING.loc[next_idx, 'g_revisee_SAMP']  # taux t -> t+1

    if pd.isna(samp_next) or pd.isna(g_next):
        TABLEAU_DN_MINING.loc[i, 'SAMP_CORRIGE'] = 0
        continue

    # Équation 21 : SAMP_t = SAMP_{t+1} * exp(-g_{t+1})
    TABLEAU_DN_MINING.loc[i, 'SAMP_CORRIGE'] = (
        samp_next * np.exp(-g_next)
    )

# ============================================================
# COLONNES DÉRIVÉES
# ============================================================
TABLEAU_DN_MINING['Log_SAMP_CORRIGE'] = np.log(
    TABLEAU_DN_MINING['SAMP_CORRIGE'].replace(0, np.nan)
)
TABLEAU_DN_MINING['Diff_SAMP_CORRIGE'] = (
    TABLEAU_DN_MINING['SAMP_CORRIGE'].diff()
)
TABLEAU_DN_MINING['Diff_Log_SAMP_CORRIGE'] = (
    TABLEAU_DN_MINING['Log_SAMP_CORRIGE'].diff()
)

# ============================================================
# VÉRIFICATION
# ============================================================
print(
    TABLEAU_DN_MINING[[
        'Annee',
        'VIIRS_SUM_RESAMPL_MINING',
        'g_revisee_SAMP',
        'SAMP_CORRIGE'
    ]].to_string()
)



#%% MODELE CHEN
alpha_mine = 0.45   # élasticité lumière → PIB au niveau du site, même valeur
                    # que l'alpha territorial (l. ~2369) ; avec rho = 0.94, le
                    # poids effectif de la luminosité propre au site est
                    # (1 - rho) * alpha = 0.027, soit 2.7 %.

## Modele Chen pour predire le PIB Minier
## Entités : 5 mines (Meadowbank, Meliadine, Hope Bay, Baffinland, Goose) + nunavut_reste
##
## Formulation déployée (éq. 3.25 à 3.27 du mémoire) :
##   ancrage 2024 : PIB_m,2024 = PIB_EN,2024 × DN_m,2024 / Σ_m' DN_m',2024
##                  (somme sur les 6 entités : 5 mines + nunavut_reste)
##   taux territorial : y*_t   = rho·Δln PIB_EN,t + (1-rho)·Δln DN_Nunavut,t
##   taux du site     : g*_m,t = rho·y*_t + (1-rho)·alpha_mine·Δln DN_m,t
##                      (repli sur y*_t si Δln DN_m,t n'est pas définie)
##   rétropolation    : PIB_m,t = PIB_m,t+1 · exp(-g*_m,t+1)
##   affichage        : 0 si DN_m,t <= SEUIL_DN_CHEN, la chaîne latente se
##                      poursuivant à travers ces années.
## Poids effectifs : rho² = 0.884 (croissance officielle), rho(1-rho) = 0.056
## (luminosité territoriale), (1-rho)·alpha_mine = 0.027 (luminosité du site).

VIIRS_NUNAVUT_SEL = DN_DONNEES_NUNAVUT_2000_2024[["Nom_Fr","Annee", "VIIRS_SUM_RESAMPL"]].copy()
VIIRS_NUNAVUT_SEL = VIIRS_NUNAVUT_SEL.rename(columns={"Nom_Fr": "Nom"})

VIIRS_MINE_NUNAVUT = pd.concat([VIIRS_MINE, VIIRS_NUNAVUT_SEL], ignore_index=True)


# Pivoter le DataFrame
VIIRS = VIIRS_MINE_NUNAVUT.pivot(index='Annee', columns='Nom', values='VIIRS_SUM_RESAMPL')
VIIRS = VIIRS.reset_index()

# Calculer la somme des cinq mines pour chaque année (Goose incluse)

# Calculer nunavut_reste = Nunavut moins les cinq mines (Goose comprise)
VIIRS['nunavut_reste'] = VIIRS['Nunavut'] - VIIRS['Mine_Meadowbank'] - VIIRS['Mine_Meliadine'] - VIIRS['Mine_Hope_Bay'] - VIIRS['Mine_Baffinland'] - VIIRS['Mine_Goose']
VIIRS['Total_Mine'] = VIIRS['Mine_Meadowbank'] + VIIRS['Mine_Meliadine'] + VIIRS['Mine_Hope_Bay'] + VIIRS['Mine_Baffinland'] + VIIRS['Mine_Goose']



# Sélectionner uniquement les colonnes Annee et PIB_EN dans DATA_PIB_DN_2012_2024

# Fusionner par année
#VIIRS = VIIRS.merge(DATA_PIB_DN_2012_2024[["Annee", "PIB_EN"]], on="Annee", how="left")


# Méthode correcte et recommandée (syntaxe pandas standard)
VIIRS_MINE_SEL = VIIRS[['Annee', 'Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay',
                        'Mine_Baffinland', 'Mine_Goose', 'nunavut_reste']].copy()


# Format long avec pd.melt()
VIIRS_MINE_SEL_LONG = VIIRS_MINE_SEL.melt(
    id_vars='Annee',              # variable(s) qui restent fixes
    value_vars=['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay',
                'Mine_Baffinland', 'Mine_Goose', 'nunavut_reste'],  # colonnes à "fondre" (5 mines + reste)
    var_name='Mine',              # nom de la nouvelle colonne avec les noms des mines
    value_name='VIIRS_SUM_RESAMPL'           # nom de la nouvelle colonne avec les valeurs
)

# 3. Trier pour que le calcul soit correct
VIIRS_MINE_SEL_LONG = VIIRS_MINE_SEL_LONG.sort_values(['Mine', 'Annee']).reset_index(drop=True)

# NB : Hope Bay affiche DN=0 en 2012 — extinction RÉELLE (site fermé,
# suspension des activités avant la reprise par TMAC en 2013). Le zéro est
# conservé tel quel ; l'éq. 21 ci-dessous affiche PIB=0 cette année-là tout
# en poursuivant la chaîne de rétropolation à travers l'année éteinte, afin
# de ne pas effacer les années antérieures d'activité.
# Goose (Back River) : DN = 0 en 2012-2017 et 2019 (site non construit),
# lumières de chantier 2018 et 2020-2024 ; en 2000-2011 son DN n'est que le
# plancher de la conversion DMSP→VIIRS (≈ 0,035, comme Meliadine ou Baffinland
# avant leur construction). Seuil de détection ci-dessous (SEUIL_DN_CHEN).
#
# Seuil de détection (chap. 3, modèle Chen : « VIIRS_{m,t} <= 1 → PIB = 0 ») :
# en dessous, le site est réputé sans activité observable et son PIB est
# AFFICHÉ à 0, la chaîne latente de rétropolation se poursuivant à travers
# ces années. Sans ce seuil, le plancher DMSP (> 0) ferait afficher le niveau
# latent : jusqu'à V23, 1-5 M$ par mine historique en 2005-2007 et, pour
# Goose, 42-63 M$ en 2005-2011 (site inexistant). Mettre 0 pour retrouver
# l'ancien comportement (test DN == 0).
SEUIL_DN_CHEN = 1.0
VIIRS_MINE_SEL_LONG = compute_log_and_diff_lum(
    VIIRS_MINE_SEL_LONG, value_col="VIIRS_SUM_RESAMPL", group_col="Mine"
)



MINE_SEL = VIIRS_MINE_SEL_LONG.copy()
PIB_SEL = DN_DONNEES_NUNAVUT_2000_2024[["Annee", "PIB_EN", "Diff_Log_PIB_EN"]]

# Fusion sur l'année
TABLE_MINE_PIB_SEL_1 = MINE_SEL.merge(PIB_SEL, on="Annee", how="left")

# Trier par mine et année
TABLE_MINE_PIB_SEL_1 = TABLE_MINE_PIB_SEL_1.sort_values(["Mine", "Annee"]).reset_index(drop=True)



annee_ref = 2024

TABLE_MINE_PIB_SEL_2024 = TABLE_MINE_PIB_SEL_1[TABLE_MINE_PIB_SEL_1["Annee"] == annee_ref].copy()

total_viirs_2024 = TABLE_MINE_PIB_SEL_2024["VIIRS_SUM_RESAMPL"].sum()
pib_total_2024 = TABLE_MINE_PIB_SEL_2024["PIB_EN"].iloc[0]

TABLE_MINE_PIB_SEL_2024["PIB_MINE"] = (
    pib_total_2024 *
    TABLE_MINE_PIB_SEL_2024["VIIRS_SUM_RESAMPL"] / total_viirs_2024
)

TABLE_MINE_PIB_SEL_1["PIB_MINE"] = None

TABLE_MINE_PIB_SEL_1.loc[TABLE_MINE_PIB_SEL_1["Annee"] == annee_ref, "PIB_MINE"] = TABLE_MINE_PIB_SEL_2024["PIB_MINE"].values



# Équation 2 : y*_it = rho * y_it + (1 - rho) * y'_it
DN_DONNEES_NUNAVUT_2000_2024["y_star"] = rho * DN_DONNEES_NUNAVUT_2000_2024["Diff_Log_PIB_EN"] + (1 - rho) * DN_DONNEES_NUNAVUT_2000_2024["Diff_Log_VIIRS_SUM_RESAMPL"]
print(DN_DONNEES_NUNAVUT_2000_2024[["Diff_Log_PIB_EN", "Diff_Log_VIIRS_SUM_RESAMPL", "y_star"]].head(10))

TABLE_MINE_PIB_SEL = TABLE_MINE_PIB_SEL_1[["Annee", "Mine", "VIIRS_SUM_RESAMPL","PIB_MINE","PIB_EN",'Diff_Log_VIIRS_SUM_RESAMPL','Diff_Log_PIB_EN']].copy()

# Trier par Mine et Annee
TABLE_MINE_PIB_SEL = TABLE_MINE_PIB_SEL.sort_values(["Mine", "Annee"]).reset_index(drop=True)

# Calculer DN_t-1 par groupe Mine
TABLE_MINE_PIB_SEL["DN_lag"] = TABLE_MINE_PIB_SEL.groupby("Mine")["VIIRS_SUM_RESAMPL"].shift(1)

# Variation logarithmique de la luminosité du site : Δln DN_ij,t =
# ln(DN_ij,t) - ln(DN_ij,t-1), conforme à l'éq. 3.26 du mémoire (le taux
# territorial y* est lui aussi une différence de logarithmes). Non définie
# quand l'une des deux années est éteinte ou manquante (DN <= 0) : la valeur
# est alors NaN et le taux territorial prend le relais (cf. eq20).
# NB : on recalcule ici à partir des DN bruts plutôt que d'utiliser la colonne
# Diff_Log_VIIRS_SUM_RESAMPL de compute_log_and_diff_lum, qui remplace les
# DN <= 0 par 1 avant le logarithme — substitution acceptable pour la série
# territoriale (toujours éclairée) mais qui créerait ici des sauts artificiels
# à l'allumage d'un site (ln DN - ln 1).
_dn_t   = pd.to_numeric(TABLE_MINE_PIB_SEL["VIIRS_SUM_RESAMPL"], errors="coerce")
_dn_tm1 = pd.to_numeric(TABLE_MINE_PIB_SEL["DN_lag"], errors="coerce")
TABLE_MINE_PIB_SEL["dlog_DN"] = np.where(
    (_dn_t > 0) & (_dn_tm1 > 0),
    np.log(_dn_t.where(_dn_t > 0)) - np.log(_dn_tm1.where(_dn_tm1 > 0)),
    np.nan,
)

# Fusionner avec y_star national (Nunavut)
TABLE_MINE_PIB_SEL = TABLE_MINE_PIB_SEL.merge(
    DN_DONNEES_NUNAVUT_2000_2024[["Annee", "y_star"]],
    on="Annee", how="left"
)

# Equation 20 (eq. 3.26 du mémoire)
# gy*_ij,t = rho * y*_i,t + (1-rho) * alpha * Dln DN_ij,t   si Dln DN definie
#          = y*_i,t                                          sinon (site eteint
#            ou annee precedente manquante : la luminosite du site n'apporte
#            aucune information, seul le taux territorial pondere s'applique)


def eq20(row):
    if pd.isna(row["dlog_DN"]):
        return row["y_star"]  # DN_t ou DN_t-1 <= 0 => taux national
    return rho * row["y_star"] + (1 - rho) * alpha_mine * row["dlog_DN"]

TABLE_MINE_PIB_SEL["gy_star"] = TABLE_MINE_PIB_SEL.apply(eq20, axis=1)

print(TABLE_MINE_PIB_SEL[["Annee", "Mine", "VIIRS_SUM_RESAMPL", "DN_lag", "dlog_DN", "y_star", "gy_star"]].head(20))



# Variante écartée : imposer gy* = 0 l'année où DN_t = 0 (« pas d'activité »).
# Elle gèle le niveau latent au lieu de le rétropoler et efface donc les années
# d'activité antérieures à une extinction temporaire (Hope Bay 2012). Le code
# retenu conserve la chaîne latente et met seulement l'AFFICHAGE à 0 sous le
# seuil de détection (cf. éq. 21 ci-dessous).



# Equation 21 (rétropolation, gy* en différences ARRIÈRE) :
#   niveau latent : L_ij,t = L_ij,t+1 * exp(-gy*_ij,t+1)
#   (gy* étant un taux logarithmique, l'opérateur inverse est exp(-g) et non
#    1/(1+g) ; cf. éq. 3.27 du mémoire et rapport d'évaluation de juillet 2026)
#   affichage     : PIB_ij,t = L_ij,t   si DN_ij,t > SEUIL_DN_CHEN
#                            = 0        sinon (extinction réelle ou plancher
#                              de conversion DMSP ; la chaîne latente L
#                              continue à travers l'année)
# La valeur de base est PIB_MINE en 2024 (dernière année connue) ;
# on remonte en arrière à partir de 2024.
TABLE_MINE_PIB_SEL = TABLE_MINE_PIB_SEL.sort_values(["Mine", "Annee"]).reset_index(drop=True)

for mine, group in TABLE_MINE_PIB_SEL.groupby("Mine"):
    idx = sorted(group.index.tolist(), reverse=True)  # du plus récent au plus ancien

    # gy_star est en différences ARRIÈRE (croissance t-1 -> t, indexée en t) :
    # le passage de PIB_{t+1} à PIB_t applique donc exp(-gy_star_{t+1}).
    # La chaîne de niveau (chain) est poursuivie MÊME à travers une année
    # sous le seuil de détection (extinction réelle, ex. Hope Bay 2012 — site
    # fermé) : cette année-là est AFFICHÉE à 0, mais le niveau latent continue
    # de se rétropoler pour ne pas effacer les années antérieures d'activité.
    chain   = np.nan   # niveau latent de l'année t+1 (visitée juste avant)
    gy_next = np.nan   # gy_star de l'année t+1

    for pos, i in enumerate(idx):
        dn  = TABLE_MINE_PIB_SEL.loc[i, "VIIRS_SUM_RESAMPL"]
        gy  = TABLE_MINE_PIB_SEL.loc[i, "gy_star"]
        pib = TABLE_MINE_PIB_SEL.loc[i, "PIB_MINE"]

        # Année de base 2024 : déjà calculée, elle initialise la chaîne
        if pd.notna(pib):
            chain   = float(pib)
            gy_next = gy
            continue

        # Niveau latent de l'année t : PIB_t = PIB_{t+1} * exp(-gy_star_{t+1})
        if pd.isna(chain) or pd.isna(gy_next):
            chain = np.nan
        else:
            chain = chain * np.exp(-gy_next)

        # Affichage : sous le seuil de détection (extinction réelle ou plancher
        # DMSP) -> 0 ; sinon niveau latent
        if pd.isna(dn) or dn <= SEUIL_DN_CHEN:
            TABLE_MINE_PIB_SEL.loc[i, "PIB_MINE"] = 0
        else:
            TABLE_MINE_PIB_SEL.loc[i, "PIB_MINE"] = chain if pd.notna(chain) else None

        gy_next = gy

print(TABLE_MINE_PIB_SEL[["Annee", "Mine", "VIIRS_SUM_RESAMPL", "gy_star", "PIB_MINE"]])



TABLE_MINE_PIB_SEL["POURCENTAGE_PIB"] = (
    TABLE_MINE_PIB_SEL["PIB_MINE"] /
    TABLE_MINE_PIB_SEL.groupby("Annee")["PIB_MINE"].transform("sum")
) * 100


#%% ROBUSTESSE — SENSIBILITÉ DU MODÈLE CHEN AUX PARAMÈTRES (ρ, α)
################################################################################
# TEST DE ROBUSTESSE : SENSIBILITÉ DU MODÈLE CHEN À ρ ET α
#
# Référence : Chen & Nordhaus (2011) « Using luminosity data as a proxy for
# economic statistics », PNAS 108(21); Henderson, Storeygard & Weil (2012)
# « Measuring Economic Growth from Outer Space », AER 102(2).
#
# Le modèle Chen agrège deux signaux (taux statistique + taux satellitaire)
# via deux paramètres clés :
#
#   y*_t      = ρ × Diff_Log_PIB_t  +  (1-ρ) × Diff_Log_VIIRS_t      (eq. 2)
#   gy*_i,t   = ρ × y*_t            +  (1-ρ) × α × Δln DN_i,t         (eq. 20)
#
#   ρ : poids accordé à la mesure statistique du taux national
#   α : élasticité lumière → PIB au niveau mine (Δln DN → croissance)
#
# Grille testée :
#   ρ ∈ {0.80, 0.90, 0.94, 0.98}
#   α ∈ {0.30, 0.45, 0.60, 1.33}  (gamme Henderson 2012 / Pinkovskiy & Sala-i-
#                                  Martin 2016 ; 1.33 = variante haute, valeur
#                                  déployée jusqu'au 22 sept. 2026)
#   → 16 scénarios × 5 mines × 25 années
#
# Cas central de référence pour le calcul des écarts : (ρ=0.94, α=0.45), soit
# les valeurs les plus citées dans la littérature ET le couple effectivement
# déployé (rho, alpha_mine) : la case centrale de la grille est donc à 0,0 %
# et le test de robustesse porte bien sur le modèle publié.
#
# Sortie : Excel multi-feuilles + heatmap d'écart + trajectoires + table LaTeX.
################################################################################

print("\n" + "=" * 78)
print("  TEST DE ROBUSTESSE — SENSIBILITÉ CHEN AUX PARAMÈTRES (ρ, α)")
print("=" * 78)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Paramètres de la grille
# ─────────────────────────────────────────────────────────────────────────────
RHO_GRID   = [0.80, 0.90, 0.94, 0.98]
ALPHA_GRID = [0.30, 0.45, 0.60, 1.33]   # 1.33 = variante haute conservée pour
                                        # mémoire (valeur déployée jusqu'au
                                        # 22 sept. 2026)
_RHO_REF, _ALPHA_REF = 0.94, 0.45    # cas central pour le calcul des écarts ;
                                     # c'est aussi le couple déployé
                                     # (rho, alpha_mine) du pipeline principal

_MINES_CHEN = ["Mine_Meadowbank", "Mine_Meliadine", "Mine_Hope_Bay",
               "Mine_Baffinland", "Mine_Goose"]          # 5 mines (Goose en dernier)
_LABELS_CHEN = {
    "Mine_Meadowbank": "Mine Meadowbank",
    "Mine_Meliadine":  "Mine Meliadine",
    "Mine_Hope_Bay":   "Mine Hope Bay",
    "Mine_Baffinland": "Mine Baffinland",
    "Mine_Goose":      "Mine Goose",
}

# ─────────────────────────────────────────────────────────────────────────────
# 2. Fonction qui réplique le pipeline Chen avec (ρ, α) paramétriques
# ─────────────────────────────────────────────────────────────────────────────
def _chen_estim_param(rho_val, alpha_val, base_table, nat_data, annee_ref=2024):
    """
    Reproduit le pipeline du modèle Chen avec ρ et α paramétriques.

    base_table : TABLE_MINE_PIB_SEL (Annee, Mine, VIIRS_SUM_RESAMPL,
                 DN_lag, dlog_DN — variation logarithmique Δln DN du site,
                 NaN si l'une des deux années est éteinte —, et PIB_MINE
                 pour la seule année d'ancrage)
    nat_data   : DN_DONNEES_NUNAVUT_2000_2024 (Diff_Log_PIB_EN,
                 Diff_Log_VIIRS_SUM_RESAMPL)
    Retourne   : DataFrame [Annee, Mine, PIB_MINE].
    """
    # (a) y_star national paramétrique (eq. 2)
    _dn = nat_data[["Annee", "Diff_Log_PIB_EN",
                    "Diff_Log_VIIRS_SUM_RESAMPL"]].copy()
    _dn["y_star_p"] = (
        rho_val * _dn["Diff_Log_PIB_EN"]
        + (1 - rho_val) * _dn["Diff_Log_VIIRS_SUM_RESAMPL"]
    )

    # (b) Copie de la table mine, on garde uniquement l'ancrage à annee_ref
    _tmp = base_table[["Annee", "Mine", "VIIRS_SUM_RESAMPL",
                       "DN_lag", "dlog_DN", "PIB_MINE"]].copy()
    _tmp.loc[_tmp["Annee"] != annee_ref, "PIB_MINE"] = np.nan
    _tmp["PIB_MINE"] = pd.to_numeric(_tmp["PIB_MINE"], errors="coerce")

    # (c) Joindre y_star paramétrique
    _tmp = _tmp.merge(_dn[["Annee", "y_star_p"]], on="Annee", how="left")

    # (d) gy_star paramétrique (eq. 20) : Δln DN du site, repli sur le taux
    #     territorial quand la variation logarithmique n'est pas définie
    def _eq20_param(row):
        if pd.isna(row["dlog_DN"]):
            return row["y_star_p"]
        return (rho_val * row["y_star_p"]
                + (1 - rho_val) * alpha_val * row["dlog_DN"])
    _tmp["gy_star_p"] = _tmp.apply(_eq20_param, axis=1)

    # (e) Remontée temporelle depuis annee_ref
    _tmp = _tmp.sort_values(["Mine", "Annee"]).reset_index(drop=True)
    for _mine, _grp in _tmp.groupby("Mine"):
        _idx = sorted(_grp.index.tolist(), reverse=True)
        # Chaîne latente + taux t+1 (diff. arrière), rétropolée par exp(-g)
        # — cf. éq. 21 du pipeline principal : une année sous le seuil de
        # détection est affichée à 0 mais ne casse pas la rétropolation des
        # années antérieures.
        _chain   = np.nan
        _gy_next = np.nan
        for _pos, _i in enumerate(_idx):
            _dn_v = _tmp.loc[_i, "VIIRS_SUM_RESAMPL"]
            _gy_v = _tmp.loc[_i, "gy_star_p"]
            _pib  = _tmp.loc[_i, "PIB_MINE"]
            if pd.notna(_pib):
                _chain   = float(_pib)
                _gy_next = _gy_v
                continue
            if pd.isna(_chain) or pd.isna(_gy_next):
                _chain = np.nan
            else:
                _chain = _chain * np.exp(-_gy_next)
            if pd.isna(_dn_v) or _dn_v <= SEUIL_DN_CHEN:   # même seuil que le pipeline principal
                _tmp.loc[_i, "PIB_MINE"] = 0
            else:
                _tmp.loc[_i, "PIB_MINE"] = _chain if pd.notna(_chain) else np.nan
            _gy_next = _gy_v

    return _tmp[["Annee", "Mine", "PIB_MINE"]]

# ─────────────────────────────────────────────────────────────────────────────
# 3. Exécution sur la grille 4 × 4 = 16 scénarios
# ─────────────────────────────────────────────────────────────────────────────
_RESULTS = []
for _rho in RHO_GRID:
    for _alpha in ALPHA_GRID:
        _df = _chen_estim_param(
            _rho, _alpha,
            TABLE_MINE_PIB_SEL, DN_DONNEES_NUNAVUT_2000_2024
        )
        _df["rho"]      = _rho
        _df["alpha"]    = _alpha
        _df["scenario"] = f"ρ={_rho:.2f}, α={_alpha:.2f}"
        _RESULTS.append(_df)
        print(f"  ✔ Scénario ρ={_rho:.2f}, α={_alpha:.2f} calculé")

SENS_CHEN = pd.concat(_RESULTS, ignore_index=True)
SENS_CHEN["PIB_MINE"] = pd.to_numeric(SENS_CHEN["PIB_MINE"], errors="coerce")
SENS_CHEN = SENS_CHEN[SENS_CHEN["Mine"].isin(_MINES_CHEN)].reset_index(drop=True)
# Fenêtre de publication : 2005-2024, cohérente avec le déploiement principal
# du modèle Chen (2000-2004 = plancher DMSP, exclues des exports et figures).
SENS_CHEN = SENS_CHEN[SENS_CHEN["Annee"] >= 2005].reset_index(drop=True)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Référence = cas central (ρ=0.94, α=0.45) → calcul des écarts
# ─────────────────────────────────────────────────────────────────────────────
_REF = (
    SENS_CHEN[(SENS_CHEN["rho"] == _RHO_REF) & (SENS_CHEN["alpha"] == _ALPHA_REF)]
    [["Annee", "Mine", "PIB_MINE"]]
    .rename(columns={"PIB_MINE": "PIB_REF"})
)
SENS_CHEN = SENS_CHEN.merge(_REF, on=["Annee", "Mine"], how="left")
SENS_CHEN["Ecart_abs"] = SENS_CHEN["PIB_MINE"] - SENS_CHEN["PIB_REF"]
SENS_CHEN["Ecart_pct"] = (
    100 * SENS_CHEN["Ecart_abs"] / SENS_CHEN["PIB_REF"].replace(0, np.nan)
)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Synthèses (période 2010–2024, post-ouverture des mines)
# ─────────────────────────────────────────────────────────────────────────────
_PERIODE = (SENS_CHEN["Annee"] >= 2010) & (SENS_CHEN["Annee"] <= 2024)

_PER_MINE = (
    SENS_CHEN[_PERIODE]
    .groupby(["Mine", "rho", "alpha"])
    .agg(
        PIB_moy_2010_2024 = ("PIB_MINE",  "mean"),
        Ecart_pct_moy     = ("Ecart_pct", lambda s: s.abs().mean()),
        Ecart_pct_max     = ("Ecart_pct", lambda s: s.abs().max()),
    )
    .reset_index()
    .sort_values(["Mine", "rho", "alpha"])
)

# Synthèse globale : 4 mines historiques seulement. Goose n'a que 3-4 années de
# rampe de construction (Δln DN de 1,82 en 2021 à 0,65 en 2024, soit +518 % à
# +92 % par an) : ses écarts inter-scénarios domineraient la moyenne. Elle reste dans les sorties PAR MINE (_PER_MINE,
# heatmap, trajectoires, feuilles Excel).
_HIST_CHEN = SENS_CHEN["Mine"] != "Mine_Goose"
_PER_SCEN = (
    SENS_CHEN[_PERIODE & _HIST_CHEN]
    .groupby(["rho", "alpha"])
    .agg(
        Ecart_pct_moy = ("Ecart_pct", lambda s: s.abs().mean()),
        Ecart_pct_max = ("Ecart_pct", lambda s: s.abs().max()),
        PIB_global    = ("PIB_MINE",  "mean"),
    )
    .reset_index()
    .sort_values(["rho", "alpha"])
)

print("\n  --- Écart |%| moyen vs cas central (ρ=0.94, α=0.45) — par scénario ---")
print(_PER_SCEN.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

# ─────────────────────────────────────────────────────────────────────────────
# 6. Export Excel multi-feuilles
# ─────────────────────────────────────────────────────────────────────────────
_path_xl_sens = os.path.join(tab_dir, "tableau_sensibilite_chen_rho_alpha.xlsx")
try:
    with pd.ExcelWriter(_path_xl_sens, engine="openpyxl") as _xl:
        _PER_SCEN.to_excel(_xl, sheet_name="synthese_grille",   index=False)
        _PER_MINE.to_excel(_xl, sheet_name="synthese_par_mine", index=False)
        SENS_CHEN.to_excel(_xl, sheet_name="series_completes",  index=False)
        for _m in _MINES_CHEN:
            _piv = (_PER_MINE[_PER_MINE["Mine"] == _m]
                    .pivot(index="rho", columns="alpha",
                           values="Ecart_pct_moy").round(2))
            _piv.to_excel(_xl, sheet_name=f"ecart_pct_{_m[:25]}")
    print(f"\n  ✔ Excel exporté : {_path_xl_sens}")
except Exception as _e:
    print(f"  ⚠ Export Excel échoué : {_e}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Heatmap (3×2, 5 mines + 6e case masquée) — écart |%| moyen par mine × (ρ, α)
# ─────────────────────────────────────────────────────────────────────────────
fig_sens_h, axes_sens_h = plt.subplots(3, 2, figsize=(13, 14.5), facecolor="white")
_vmax_h = max(_PER_MINE.loc[_PER_MINE["Mine"] != "Mine_Goose", "Ecart_pct_moy"].max(), 1.0)  # échelle : 4 mines historiques (Goose sature)

for _ax_h, _mine in zip(axes_sens_h.flatten(), _MINES_CHEN):
    _piv_m = (_PER_MINE[_PER_MINE["Mine"] == _mine]
              .pivot(index="rho", columns="alpha", values="Ecart_pct_moy"))
    _im = _ax_h.imshow(_piv_m.values, aspect="auto", cmap="RdYlGn_r",
                       vmin=0, vmax=_vmax_h)
    for _i in range(_piv_m.shape[0]):
        for _j in range(_piv_m.shape[1]):
            _v = _piv_m.values[_i, _j]
            _col_t = _couleur_texte(_im.cmap(_im.norm(_v)))
            _ax_h.text(_j, _i, _fr(_v, 1) + " %", ha="center", va="center",
                       color=_col_t, fontsize=10, fontfamily="serif")
    _ax_h.set_xticks(range(len(_piv_m.columns)))
    _ax_h.set_xticklabels([_fr(a, 2) for a in _piv_m.columns])
    _ax_h.set_yticks(range(len(_piv_m.index)))
    _ax_h.set_yticklabels([_fr(r, 2) for r in _piv_m.index])
    _ax_h.set_xlabel(r"$\alpha$ (élasticité lumière→PIB)", fontsize=10)
    _ax_h.set_ylabel(r"$\rho$ (poids stat. national)",      fontsize=10)
    _ax_h.set_title(_LABELS_CHEN.get(_mine, _mine), fontsize=11, fontweight="bold")
    plt.colorbar(_im, ax=_ax_h, fraction=0.04, pad=0.04,
                 label="|Écart| % moyen")

# 6e case de la grille 3×2 (5 mines) : masquée
axes_sens_h.flatten()[5].axis("off")

plt.suptitle("Sensibilité du modèle Chen — écart |%| moyen par rapport au cas central (ρ=0,94 ; α=0,45)\n"
             "Période 2010–2024, par mine",
             fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
_fp_heat_sens = os.path.join(fig_dir, "robustesse_chen_heatmap_rho_alpha.png")
plt.savefig(_fp_heat_sens, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
print(f"  ✔ Heatmap sauvegardée : {_fp_heat_sens}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Trajectoires PIB par mine sous les 16 scénarios (3×2, 5 mines + 6e case masquée)
# ─────────────────────────────────────────────────────────────────────────────
fig_sens_t, axes_sens_t = plt.subplots(3, 2, figsize=(15, 13.8), facecolor="white")
_n_scen   = len(RHO_GRID) * len(ALPHA_GRID)
_palette  = plt.get_cmap("viridis", _n_scen)
_color_map = {}
_ii = 0
for _r in RHO_GRID:
    for _a in ALPHA_GRID:
        _color_map[(_r, _a)] = _palette(_ii)
        _ii += 1

for _ax_t, _mine in zip(axes_sens_t.flatten(), _MINES_CHEN):
    _sub_m = SENS_CHEN[SENS_CHEN["Mine"] == _mine]
    for (_r, _a), _g in _sub_m.groupby(["rho", "alpha"]):
        _g = _g.sort_values("Annee")
        _is_ref = (_r == _RHO_REF and _a == _ALPHA_REF)
        _ax_t.plot(
            _g["Annee"], _g["PIB_MINE"],
            color=_color_map[(_r, _a)],
            linewidth=2.6 if _is_ref else 1.1,
            alpha=1.0   if _is_ref else 0.60,
            zorder=6    if _is_ref else 3,
            label=f"ρ={_fr(_r, 2)} ; α={_fr(_a, 2)}" + (" (réf.)" if _is_ref else "")
        )
    _ax_t.set_title(_LABELS_CHEN.get(_mine, _mine),
                    fontsize=11, fontweight="bold")
    _ax_t.set_xlabel("Année", fontsize=10)
    _ax_t.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    _ax_t.set_ylabel("PIB mine (M$ CAD 2017)", fontsize=10)
    _ax_t.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
    _ax_t.spines["top"].set_visible(False)
    _ax_t.spines["right"].set_visible(False)
    _ax_t.grid(True, linestyle=":", linewidth=0.5, color="#CCCCCC")
    _ax_t.set_axisbelow(True)
    _ax_t.legend(fontsize=7, ncol=2, framealpha=0.9, loc="best")

# 6e case de la grille 3×2 (5 mines) : masquée
axes_sens_t.flatten()[5].axis("off")

plt.suptitle("Sensibilité Chen — trajectoires du PIB par mine sous 16 scénarios "
             "(ρ × α)",
             fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
_fp_traj_sens = os.path.join(fig_dir, "robustesse_chen_trajectoires_rho_alpha.png")
plt.savefig(_fp_traj_sens, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
print(f"  ✔ Trajectoires sauvegardées : {_fp_traj_sens}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. Table LaTeX de synthèse
# ─────────────────────────────────────────────────────────────────────────────
_path_tex_sens = os.path.join(tab_dir, "tableau_sensibilite_chen.tex")
try:
    # Cas central formaté en français pour le titre
    _rho_ref_fr   = _fmt_fr(_RHO_REF,   2)
    _alpha_ref_fr = _fmt_fr(_ALPHA_REF, 2)

    with open(_path_tex_sens, "w", encoding="utf-8") as _f:
        _f.write("\\begin{table}[htbp]\n\\centering\n")
        _f.write("\\caption{Sensibilité du modèle Chen aux paramètres "
                 "$\\rho$ et $\\alpha$ --- écart $|\\%|$ moyen 2010--2024 "
                 f"par rapport au cas central ($\\rho={_rho_ref_fr}$, "
                 f"$\\alpha={_alpha_ref_fr}$).}}\n")
        _f.write("\\label{tab:sensibilite_chen_rho_alpha}\n")
        _f.write("\\begin{tabular}{l" + "r" * len(ALPHA_GRID) + "}\n\\hline\\hline\n")
        _f.write("$\\rho$\\,\\textbackslash\\,$\\alpha$")
        for _a in ALPHA_GRID:
            _f.write(f" & $\\alpha={_fmt_fr(_a, 2)}$")
        _f.write(" \\\\\n\\hline\n")
        for _r in RHO_GRID:
            _f.write(f"$\\rho={_fmt_fr(_r, 2)}$")
            for _a in ALPHA_GRID:
                _v = _PER_SCEN[
                    (_PER_SCEN["rho"] == _r) & (_PER_SCEN["alpha"] == _a)
                ]["Ecart_pct_moy"].values
                _vv = _v[0] if len(_v) else np.nan
                _f.write(f" & {_fmt_fr(_vv, 1)}\\,\\%")
            _f.write(" \\\\\n")
        _f.write("\\hline\\hline\n")
        _f.write("\\end{tabular}\n")
        # Note sortie du tabular pour permettre le retour à la ligne automatique
        _f.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize "
                 "\\textit{Note :} Écart absolu, en \\% de la valeur du scénario central, "
                 "moyenné sur les quatre mines historiques, Goose exclue "
                 "(section~\\ref{subsec:chen_sen})."
                 "\\end{minipage}\n")
        _f.write("\\end{table}\n")
    print(f"  ✔ Table LaTeX exportée : {_path_tex_sens}")
except Exception as _e:
    print(f"  ⚠ Export LaTeX échoué : {_e}")

print("\n  ✔ Test de robustesse Chen (ρ, α) terminé.")
print("=" * 78 + "\n")


#%% MODELE SCORE


# Fenêtre du modèle Score : 2009-2023. La borne haute était fixée à 2022 alors
# que les effectifs 2023 existent (EMPLOI_MINE.xlsx) et que le modèle Emploi
# les utilise déjà : le Score perdait une année sans raison méthodologique.
TABLE_MINE_PIB_SEL_2009_2023 = TABLE_MINE_PIB_SEL[(TABLE_MINE_PIB_SEL["Annee"] >= 2009) & (TABLE_MINE_PIB_SEL["Annee"] <= 2023)]
POPULATION_2009_2023 = POPULATION_2005_2024[(POPULATION_2005_2024["Annee"] >= 2009) & (POPULATION_2005_2024["Annee"] <= 2023)]



# CRÉATION TABLEAU MINE

TABLE_VIIRS_MINE_SHARE = DMSP_VIIRS_MINE_2000_2024[["Nom","Annee", "VIIRS_SUM_RESAMPL"]].copy()

TABLE_VIIRS_MINE_SHARE = compute_log_and_diff_lum(
    TABLE_VIIRS_MINE_SHARE, value_col="VIIRS_SUM_RESAMPL", group_col="Nom"
)


TABLE_VIIRS_MINE_SHARE_2009_2023 = TABLE_VIIRS_MINE_SHARE[(TABLE_VIIRS_MINE_SHARE["Annee"] >= 2009) & (TABLE_VIIRS_MINE_SHARE["Annee"] <= 2023)]
DN_DONNEES_NUNAVUT_2009_2023 = DN_DONNEES_NUNAVUT_2005_2024[(
    DN_DONNEES_NUNAVUT_2005_2024["Annee"] >= 2009) & (
        DN_DONNEES_NUNAVUT_2005_2024["Annee"] <= 2023)]
EMPLOI_MINE = EMPLOI_MINE[(EMPLOI_MINE["Annee"] >= 2009) & (EMPLOI_MINE["Annee"] <= 2023)]

TABLE_EMPLOI = EMPLOI_MINE[
    ['Annee', 'Total_Empl_MK', 'Total_Empl_MEL', 'Total_Empl_HB', 'Total_Empl_MR', 'Total_Empl_BR']
].copy()

TABLE_EMPLOI = TABLE_EMPLOI.rename(columns={
    'Total_Empl_MK': 'Mine_Meadowbank',
    'Total_Empl_MEL': 'Mine_Meliadine',
    'Total_Empl_HB': 'Mine_Hope_Bay',
    'Total_Empl_MR': 'Mine_Baffinland',
    'Total_Empl_BR': 'Mine_Goose'
})
# Sélectionne seulement les colonnes utiles dans Table_share_2009_2023
pop_active_nunavut = POPULATION_2009_2023[['Annee', 'POP_ACTIVE']]

# Fusion avec TABLE_EMPLOI par année
TABLE_EMPLOI = TABLE_EMPLOI.merge(
    pop_active_nunavut,
    on='Annee',
    how='left'
)

# Population active élargie aux navetteurs. POP_ACTIVE (EPA) ne compte que les
# résidents du Nunavut, alors que les effectifs des sites (Total_Empl_*)
# incluent les navetteurs du Sud, qui travaillent au Nunavut et contribuent à
# son PIB (mesuré au lieu de production). On ajoute donc les navetteurs des
# 5 mines (Southern_Empl) au dénominateur : nunavut_reste devient
# POP_ACTIVE - Σ effectifs résidents des mines.
TABLE_EMPLOI = TABLE_EMPLOI.merge(
    EMPLOI_MINE[['Annee', 'Southern_Empl']], on='Annee', how='left'
)
_cols_sud = ['Southern_Empl_MB', 'Southern_Empl_MEL', 'Southern_Empl_HB',
             'Southern_Empl_MR', 'Southern_Empl_BR']
assert TABLE_EMPLOI['Southern_Empl'].notna().all(), \
    "Score : navetteurs (Southern_Empl) manquants pour une année"
assert np.allclose(EMPLOI_MINE['Southern_Empl'],
                   EMPLOI_MINE[_cols_sud].sum(axis=1)), \
    "Score : Southern_Empl différent de la somme des navetteurs des 5 mines"
TABLE_EMPLOI['POP_ACTIVE'] = TABLE_EMPLOI['POP_ACTIVE'] + TABLE_EMPLOI['Southern_Empl']
TABLE_EMPLOI = TABLE_EMPLOI.drop(columns='Southern_Empl')

# Renommer la colonne pour Nunavut
TABLE_EMPLOI.rename(columns={'POP_ACTIVE': 'Nunavut'}, inplace=True)

# Calculer nunavut_reste en restant aligné sur les années
TABLE_EMPLOI['nunavut_reste'] = (
    TABLE_EMPLOI['Nunavut']
    - TABLE_EMPLOI['Mine_Baffinland']
    - TABLE_EMPLOI['Mine_Hope_Bay']
    - TABLE_EMPLOI['Mine_Meliadine']
    - TABLE_EMPLOI['Mine_Meadowbank']
    - TABLE_EMPLOI['Mine_Goose']
)
TABLE_EMPLOI_LONG = TABLE_EMPLOI.melt(
    id_vars=['Annee'],
    value_vars=['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay', 'Mine_Baffinland', 'Mine_Goose', 'nunavut_reste'],
    var_name='Mine',
    value_name='POP_ACTIVE'
)



TABLE_PRODUCTION = DN_DONNEES_NUNAVUT_2009_2023[['Annee', 'GPMB_CAD_EN', 'GPM_CAD_EN', 'GPHB_CAD_EN', 'IPB_CAD_EN']].copy()

TABLE_PRODUCTION = TABLE_PRODUCTION.rename(columns={
    'GPMB_CAD_EN': 'Mine_Meadowbank',
    'GPM_CAD_EN': 'Mine_Meliadine',
    'GPHB_CAD_EN': 'Mine_Hope_Bay',
    'IPB_CAD_EN': 'Mine_Baffinland'
})
# Goose (Back River, B2Gold) : aucune production avant 2025 -> part de production
# nulle sur 2009-2022 (comme nunavut_reste). Goose n'entre dans le score que par
# ses parts VIIRS et emploi (construction 2021-2024, emplois des 2018).
TABLE_PRODUCTION['Mine_Goose'] = 0
TABLE_PRODUCTION['nunavut_reste'] = 0


TABLE_PRODUCTION_LONG = TABLE_PRODUCTION.melt(
    id_vars=['Annee'],
    value_vars=['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay', 'Mine_Baffinland', 'Mine_Goose', 'nunavut_reste'],
    var_name='Mine',
    value_name='PROD_MINE_CAD_EN'
)



TABLEAU_MINE = (
    TABLE_EMPLOI_LONG
    .merge(
        TABLE_PRODUCTION_LONG,
        on=['Annee', 'Mine'],
        how='outer'
    )
    .merge(
        TABLE_MINE_PIB_SEL_2009_2023[
            ['Annee', 'Mine', 'PIB_EN', 'VIIRS_SUM_RESAMPL','Diff_Log_VIIRS_SUM_RESAMPL','Diff_Log_PIB_EN']
        ],
        on=['Annee', 'Mine'],
        how='outer'
    )
)

# Trier par mine et année
TABLEAU_MINE = TABLEAU_MINE.sort_values(['Mine', 'Annee']).reset_index(drop=True)
TABLEAU_MINE = compute_log_and_diff(
    TABLEAU_MINE, value_col="POP_ACTIVE", group_col="Mine"
)

TABLEAU_MINE = compute_log_and_diff_lum(
    TABLEAU_MINE, value_col="PROD_MINE_CAD_EN", group_col="Mine"
)


## calcul du pib par mine par allocation
# --- 0) Garde seulement les 5 mines (4 productrices + Goose) et le reste du Nunavut
mines = ['Mine_Meadowbank','Mine_Meliadine','Mine_Hope_Bay','Mine_Baffinland','Mine_Goose','nunavut_reste']
TABLEAU_MINE_SEL = TABLEAU_MINE[TABLEAU_MINE['Mine'].isin(mines)].copy()

# --- 1) Shares annuels (Production, VIIRS)
TABLEAU_MINE_SEL['Total_Prod_annee'] = TABLEAU_MINE_SEL.groupby('Annee')['PROD_MINE_CAD_EN'].transform('sum')
TABLEAU_MINE_SEL['Share_Prod'] = TABLEAU_MINE_SEL['PROD_MINE_CAD_EN'] / TABLEAU_MINE_SEL['Total_Prod_annee']

TABLEAU_MINE_SEL['Total_VIIRS_annee'] = TABLEAU_MINE_SEL.groupby('Annee')['VIIRS_SUM_RESAMPL'].transform('sum')
TABLEAU_MINE_SEL['Share_VIIRS'] = TABLEAU_MINE_SEL['VIIRS_SUM_RESAMPL'] / TABLEAU_MINE_SEL['Total_VIIRS_annee']


# Shares emploi
TABLEAU_MINE_SEL['Total_Empl_annee'] = TABLEAU_MINE_SEL.groupby('Annee')['POP_ACTIVE'].transform('sum')
TABLEAU_MINE_SEL['Share_Empl'] = TABLEAU_MINE_SEL['POP_ACTIVE'] / TABLEAU_MINE_SEL['Total_Empl_annee']

#w_prod = 0.3
#w_viirs = 0.7
# --- 3) Score pondéré + normalisation (sécurité numérique)
#TABLEAU_MINE_SEL['Score_raw'] = w_prod*TABLEAU_MINE_SEL['Share_Prod'] + w_viirs*TABLEAU_MINE_SEL['Share_VIIRS']
#TABLEAU_MINE_SEL['Score'] = TABLEAU_MINE_SEL['Score_raw'] / TABLEAU_MINE_SEL.groupby('Annee')['Score_raw'].transform('sum')


# --- 4) PIB Nunavut (total) -> à partir de DN_DONNEES_NUNAVUT_2009_2023
# IMPORTANT: remplace 'PIB_EN' par le nom exact de la colonne PIB total dans DN_DONNEES_NUNAVUT_2009_2023
PIB_total = DN_DONNEES_NUNAVUT_2009_2023[['Annee','PIB_EN']].rename(columns={'PIB_EN':'PIB_Nunavut'})

TABLEAU_MINE_SEL = TABLEAU_MINE_SEL.merge(PIB_total, on='Annee', how='left')

#TABLEAU_MINE_SEL['Score_raw'] = (w_prod*TABLEAU_MINE_SEL['Share_Prod'] + w_viirs*TABLEAU_MINE_SEL['Share_VIIRS'] + w_empl*TABLEAU_MINE_SEL['Share_Empl'])
#TABLEAU_MINE_SEL['Score'] = TABLEAU_MINE_SEL['Score_raw'] / TABLEAU_MINE_SEL.groupby('Annee')['Score_raw'].transform('sum')

#TABLEAU_MINE_SEL['PIB_mine_estime'] = TABLEAU_MINE_SEL['Score'] * TABLEAU_MINE_SEL['PIB_Nunavut']
#TABLEAU_MINE_SEL['Contribution_pct'] = 100 * TABLEAU_MINE_SEL['Score']


# Résultat final
TABLE_FINAL_SCORE = TABLEAU_MINE_SEL.sort_values(['Annee','Mine']).reset_index(drop=True)


###########################################################################################
#####   GRILLE DE POIDS -- MODELE SCORE PONDERE vs VAEMP
###########################################################################################

# ============================================================
# REFERENCE : VAEMP_EN (Valeur Ajoutee Miniere officielle)
# ============================================================
VAEMP_REF = DN_DONNEES_NUNAVUT_2009_2023[['Annee', 'VAEMP_EN']].copy()
VAEMP_REF['Annee'] = VAEMP_REF['Annee'].astype(int)

# ============================================================
# BASE : 6 entites (5 mines + nunavut_reste) pour normalisation correcte
# Les shares ont ete calcules dans TABLEAU_MINE_SEL avec la somme de toutes entites
# (Goose : Share_Prod = 0 sur 2009-2022, Share_VIIRS et Share_Empl > 0 des 2018)
# ============================================================
all_entities  = ['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay',
                 'Mine_Baffinland', 'Mine_Goose', 'nunavut_reste']
mines_list_5  = ['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay', 'Mine_Baffinland', 'Mine_Goose']

TABLEAU_MINE_SCORE = TABLEAU_MINE_SEL[TABLEAU_MINE_SEL['Mine'].isin(all_entities)][
    ['Annee', 'Mine', 'Share_Prod', 'Share_VIIRS', 'Share_Empl', 'PIB_Nunavut']
].copy()
TABLEAU_MINE_SCORE[['Share_Prod', 'Share_VIIRS', 'Share_Empl']] = (
    TABLEAU_MINE_SCORE[['Share_Prod', 'Share_VIIRS', 'Share_Empl']].fillna(0)
)

# ============================================================
# FONCTION UTILITAIRE : PIB total des 5 mines pour un jeu de poids
# ============================================================
def compute_pib_5mines(df_b, mines_5, w_p, w_v, w_e):
    df_w = df_b.copy()
    df_w['Score_raw'] = (
        w_p * df_w['Share_Prod'] +
        w_v * df_w['Share_VIIRS'] +
        w_e * df_w['Share_Empl']
    )
    total_score = df_w.groupby('Annee')['Score_raw'].transform('sum')
    df_w['Score']       = df_w['Score_raw'] / total_score
    df_w['PIB_estime']  = df_w['Score'] * df_w['PIB_Nunavut']
    pib = (df_w[df_w['Mine'].isin(mines_5)]
           .groupby('Annee')['PIB_estime'].sum()
           .reset_index()
           .rename(columns={'PIB_estime': 'PIB_5mines'}))
    return pib

# ============================================================
# GRILLE DES POIDS  (pas = 0.1,  w_prod + w_viirs + w_empl = 1)
# ============================================================
step = 0.1
vals = [round(k * step, 1) for k in range(0, 11)]
weights_grid = [
    (wp, wv, round(1.0 - wp - wv, 1))
    for wp in vals for wv in vals
    if round(1.0 - wp - wv, 1) >= 0.0
]
print(f"Nombre de combinaisons testees : {len(weights_grid)}")

# ============================================================
# BOUCLE -- calcul RMSE, MAE, R2, Corr pour chaque combinaison
# ============================================================
results_poids = []
for w_p, w_v, w_e in weights_grid:
    pib_pred = compute_pib_5mines(TABLEAU_MINE_SCORE, mines_list_5, w_p, w_v, w_e)
    comp = pib_pred.merge(VAEMP_REF, on='Annee', how='inner').dropna()
    if len(comp) < 3:
        continue
    y_true = comp['VAEMP_EN'].values
    y_pred = comp['PIB_5mines'].values
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae  = np.mean(np.abs(y_true - y_pred))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2   = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else np.nan
    results_poids.append({
        'w_prod': w_p, 'w_viirs': w_v, 'w_empl': w_e,
        'RMSE': rmse, 'MAE': mae, 'R2': r2, 'Corr': corr,
        'N': int(len(comp)),
    })

TABLE_POIDS = (pd.DataFrame(results_poids)
               .sort_values('RMSE')
               .reset_index(drop=True))

print("\n===== TOP 15 combinaisons (RMSE minimal) =====")
print(TABLE_POIDS[['w_prod','w_viirs','w_empl','RMSE','MAE','R2','Corr']]
      .head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

best_rmse = TABLE_POIDS.iloc[0]
best_r2   = TABLE_POIDS.sort_values('R2', ascending=False).iloc[0]
print(f"\n  Meilleur RMSE : w_prod={best_rmse['w_prod']:.1f}  w_viirs={best_rmse['w_viirs']:.1f}"
      f"  w_empl={best_rmse['w_empl']:.1f}  |  RMSE={best_rmse['RMSE']:,.1f}  R2={best_rmse['R2']:.4f}")
print(f"  Meilleur R2   : w_prod={best_r2['w_prod']:.1f}   w_viirs={best_r2['w_viirs']:.1f}"
      f"  w_empl={best_r2['w_empl']:.1f}  |  RMSE={best_r2['RMSE']:,.1f}  R2={best_r2['R2']:.4f}")

# ------------------------------------------------------------
# Nombre d'observations de la calibration, CALCULE et non ecrit en dur :
# la fenetre du score a deja change une fois (2009-2022 -> 2009-2023) et
# la legende du tableau y avait survecu, en annoncant encore T=14.
_N_GRILLE = sorted(set(int(_n) for _n in TABLE_POIDS['N']))
assert len(_N_GRILLE) == 1, (
    f"nombre d'observations non uniforme sur la grille de poids : {_N_GRILLE}")
_T_SCORE = _N_GRILLE[0]
print('')
print(f"  Calibration de la grille de poids sur T = {_T_SCORE} observations "
      f"annuelles ({int(VAEMP_REF['Annee'].min())}-{int(VAEMP_REF['Annee'].max())})")

# ============================================================
# REGION QUASI OPTIMALE  (RMSE a moins de X% du minimum)
# ------------------------------------------------------------
# Sur T observations seulement (T = _T_SCORE), un ecart de RMSE de ~1 %
# entre deux jeux de poids n'est pas distinguable. On caracterise donc
# une REGION de combinaisons quasi optimales plutot qu'un optimum
# ponctuel, et on distingue explicitement R^2 (accord a la droite 1:1)
# et corrélation de Pearson (souvent confondus dans la redaction).
# ============================================================
_TOL_QOPT = 0.02                                   # seuil : +2 % du RMSE minimal
_rmse_min = float(TABLE_POIDS['RMSE'].min())
REGION_QOPT = (TABLE_POIDS[TABLE_POIDS['RMSE'] <= _rmse_min * (1 + _TOL_QOPT)]
               .sort_values('RMSE').reset_index(drop=True))
REGION_QOPT['Delta_RMSE_pct'] = (REGION_QOPT['RMSE'] / _rmse_min - 1.0) * 100.0

_wp_lo, _wp_hi = REGION_QOPT['w_prod'].min(),  REGION_QOPT['w_prod'].max()
_wv_lo, _wv_hi = REGION_QOPT['w_viirs'].min(), REGION_QOPT['w_viirs'].max()
_we_lo, _we_hi = REGION_QOPT['w_empl'].min(),  REGION_QOPT['w_empl'].max()

print("\n" + "=" * 78)
print(f"  REGION QUASI OPTIMALE  (RMSE <= min x (1+{_TOL_QOPT:.0%}) = {_rmse_min*(1+_TOL_QOPT):.2f} M$)")
print("=" * 78)
print(f"  Optimum ponctuel : w_prod={best_rmse['w_prod']:.1f}, "
      f"w_viirs={best_rmse['w_viirs']:.1f}, w_empl={best_rmse['w_empl']:.1f}")
print(f"    RMSE = {best_rmse['RMSE']:.2f} M$ | MAE = {best_rmse['MAE']:.2f} M$ | "
      f"R2 = {best_rmse['R2']:.3f} | correlation de Pearson = {best_rmse['Corr']:.3f}")
print(f"  Nb combinaisons dans la region : {len(REGION_QOPT)}")
print(f"  Plages de poids quasi optimales : "
      f"w_prod in [{_wp_lo:.1f} ; {_wp_hi:.1f}], "
      f"w_viirs in [{_wv_lo:.1f} ; {_wv_hi:.1f}], "
      f"w_empl in [{_we_lo:.1f} ; {_we_hi:.1f}]")
_w_dom = max([('production', float(best_rmse['w_prod'])),
              ('VIIRS',      float(best_rmse['w_viirs'])),
              ('emploi',     float(best_rmse['w_empl']))], key=lambda t: t[1])[0]
print(f"  -> lecture (5 mines, Goose incluse) : poids dominant = {_w_dom} ; "
      f"part de production {'nulle' if _wp_hi == 0 else 'non nulle'} dans la region.")
print(REGION_QOPT[['w_prod', 'w_viirs', 'w_empl', 'RMSE', 'Delta_RMSE_pct', 'R2', 'Corr']]
      .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# --- Export LaTeX de la region quasi optimale ---
# Poids en virgule décimale ; « + 0.0 » ramène à 0,0 le zéro négatif
# (round(1.0 - 0.8 - 0.2, 1) vaut -0.0 en virgule flottante)
def _fmt_poids(_v):
    return _fmt_fr(float(_v) + 0.0, 1)

_path_region_tex = os.path.join(tab_dir, "tableau_region_quasi_optimale.tex")
with open(_path_region_tex, 'w', encoding='utf-8') as _f:
    _tol_str  = f"{_TOL_QOPT:.0%}".replace('%', '\\,\\%')
    # chaine construite en string REGULIER : { et } de \mathrm{...} sont litteraux
    _caption_region = (
        "R\\'egion quasi optimale des pond\\'erations du score composite "
        "(somme des cinq mines, Goose incluse, par rapport \\`a la VAEMP officielle ; "
        "combinaisons \\`a moins de " + _tol_str + " de la RMSE minimale)"
    )
    _f.write("\\begin{table}[htbp]\n\\centering\n")
    _f.write("\\caption[R\\'egion quasi optimale des pond\\'erations du score composite]{"
             + _caption_region + "}\n")
    _f.write("\\label{tab:region_quasi_optimale}\n")
    _f.write("\\begin{tabular}{rrrrrrr}\n\\hline\\hline\n")
    _f.write("$w_{\\mathrm{prod}}$ & $w_{\\mathrm{DN}}$ & $w_{\\mathrm{empl}}$ & "
             "RMSE & $\\Delta$RMSE\\,\\% & $R^2$ & Corr \\\\\n\\hline\n")
    for _, _r in REGION_QOPT.iterrows():
        _f.write(f"{_fmt_poids(_r['w_prod'])} & {_fmt_poids(_r['w_viirs'])} & {_fmt_poids(_r['w_empl'])} & "
                 f"{_fmt_fr(_r['RMSE'], 2)} & {_fmt_fr(_r['Delta_RMSE_pct'], 2)} & "
                 f"{_fmt_fr(_r['R2'], 3)} & {_fmt_fr(_r['Corr'], 3)} \\\\\n")
    _f.write("\\hline\\hline\n\\end{tabular}\n")
    _f.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize "
             "\\textit{Note :} RMSE en millions de dollars de 2017 ; "
             "$\\Delta$RMSE\\,\\% : écart relatif à la RMSE minimale ; "
             "Corr : corrélation de Pearson.\\end{minipage}\n")
    _f.write("\\end{table}\n")
print(f"\nTableau region quasi optimale exporte : {_path_region_tex}")

_path_region_xl = os.path.join(tab_dir, "tableau_region_quasi_optimale.xlsx")
REGION_QOPT[['w_prod', 'w_viirs', 'w_empl', 'RMSE', 'Delta_RMSE_pct', 'R2', 'Corr']].to_excel(
    _path_region_xl, index=False)
print(f"Tableau region quasi optimale exporte : {_path_region_xl}")

# --- Figure : paysage RMSE (w_prod x w_viirs) + region entouree ---
_piv_rmse = (TABLE_POIDS.pivot(index='w_prod', columns='w_viirs', values='RMSE')
             .sort_index().sort_index(axis=1))
_wp_vals = list(_piv_rmse.index)
_wv_vals = list(_piv_rmse.columns)
_M = _piv_rmse.values.astype(float)

fig_qopt, ax_q = plt.subplots(figsize=(9, 7), facecolor='white')
_im = ax_q.imshow(_M, origin='lower', aspect='auto', cmap='RdYlGn_r',
                  vmin=_rmse_min, vmax=_rmse_min * 1.5, interpolation='nearest')
_thr_qopt = _rmse_min * (1 + _TOL_QOPT)
for _i in range(len(_wp_vals)):
    for _j in range(len(_wv_vals)):
        _val = _M[_i, _j]
        if np.isnan(_val):
            continue
        ax_q.text(_j, _i, _fr(_val), ha='center', va='center', fontsize=7,
                  color=_couleur_texte(_im.cmap(_im.norm(_val))))
        if _val <= _thr_qopt:
            ax_q.add_patch(mpatches.Rectangle((_j - 0.5, _i - 0.5), 1, 1, fill=False,
                           edgecolor='black', linewidth=2.2, zorder=5))
_i_opt = _wp_vals.index(round(float(best_rmse['w_prod']), 1))
_j_opt = _wv_vals.index(round(float(best_rmse['w_viirs']), 1))
ax_q.plot(_j_opt - 0.28, _i_opt + 0.28, marker='*', color='white', markeredgecolor='black',
          markeredgewidth=0.8, markersize=11, zorder=6)
ax_q.set_xticks(range(len(_wv_vals)))
ax_q.set_xticklabels([_fr(v, 1) for v in _wv_vals])
ax_q.set_yticks(range(len(_wp_vals)))
ax_q.set_yticklabels([_fr(v, 1) for v in _wp_vals])
ax_q.set_xlabel(r'$w_{\mathrm{viirs}}$  (part VIIRS)')
ax_q.set_ylabel(r'$w_{\mathrm{prod}}$  (part production)')
ax_q.set_title("Paysage de la RMSE du score composite\n"
               f"Cellules entourées : région quasi optimale (RMSE ≤ min. + {_fr(100 * _TOL_QOPT)} %) ; "
               "étoile = optimum", fontsize=11)
_cb_q = plt.colorbar(_im, ax=ax_q, fraction=0.046, pad=0.02)
_cb_q.set_label("RMSE (M$ CAD 2017)")
ax_q.text(0.02, -0.14, r"$w_{\mathrm{empl}} = 1 - w_{\mathrm{prod}} - w_{\mathrm{viirs}}$",
          transform=ax_q.transAxes, fontsize=9, style='italic')
plt.tight_layout()
_fp_qopt = os.path.join(fig_dir, "region_quasi_optimale_score.png")
plt.savefig(_fp_qopt, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Figure region quasi optimale exportee : {_fp_qopt}")
plt.show()

# ============================================================
# EXPORT EXCEL : grille complete
# ============================================================
output_poids = os.path.join(tab_dir, "tableau_grille_poids.xlsx")
with pd.ExcelWriter(output_poids, engine='openpyxl') as writer:
    TABLE_POIDS[['w_prod','w_viirs','w_empl','RMSE','MAE','R2','Corr']].to_excel(
        writer, sheet_name='Grille_poids', index=False)
print(f"\nTableau des poids exporte : {output_poids}")


# ============================================================
# EXPORT LATEX : grille complete
# ============================================================
output_poids = os.path.join(tab_dir, "tableau_grille_poids.tex")

_cols_lt    = ['w_prod', 'w_viirs', 'w_empl', 'RMSE', 'MAE', 'R2', 'Corr']
_headers_lt = [r'$w_{\mathrm{prod}}$', r'$w_{\mathrm{DN}}$', r'$w_{\mathrm{empl}}$',
               'RMSE', 'MAE', r'$R^2$', 'Corr']
_n_cols_lt  = len(_headers_lt)
_caption_lt = ("Grille de pondérations testées et indicateurs de performance "
               "(RMSE, MAE, $R^2$, corrélation) du score composite.")

# ── Notes alignées sur la largeur du tableau ─────────────────────────────────
# Usage des publications (comme l'extension threeparttable) : la note commence au bord gauche
# du tableau et s'arrête à son bord droit. Sans extension supplémentaire : LaTeX mesure le
# tableau dans une boîte (\boitenotetab) et la note (minipage) prend cette largeur
# (\largeurnotetab). Les deux registres sont créés une seule fois dans le document.
_DEF_NOTE_TAB = (r"\ifdefined\boitenotetab\else\newsavebox{\boitenotetab}"
                 r"\newlength{\largeurnotetab}\fi" + "\n")

with open(output_poids, 'w', encoding='utf-8') as _f:
    # Largeur du tableau, mesurée dans une boîte (mêmes en-têtes, mêmes lignes) pour la note
    _lignes_lt = [
        f"{_fmt_poids(_row['w_prod'])} & {_fmt_poids(_row['w_viirs'])} & {_fmt_poids(_row['w_empl'])} & "
        f"{_fmt_fr(_row['RMSE'], 4)} & {_fmt_fr(_row['MAE'], 4)} & "
        f"{_fmt_fr(_row['R2'], 4)} & {_fmt_fr(_row['Corr'], 4)}"
        for _, _row in TABLE_POIDS[_cols_lt].iterrows()
    ]
    _f.write(_DEF_NOTE_TAB)
    _f.write(r"\sbox{\boitenotetab}{\begin{tabular}{" + "r" * _n_cols_lt + "}"
             + " & ".join(_headers_lt) + r" \\" + "\n"
             + (r" \\" + "\n").join(_lignes_lt) + r" \\" + "\n"
             + r"\end{tabular}}\setlength{\largeurnotetab}{\wd\boitenotetab}" + "\n")
    _f.write(r"\setlength{\LTpost}{0pt}" + "\n")          # note collée sous le tableau
    _f.write(r"\begin{longtable}{" + "r" * _n_cols_lt + "}" + "\n")
    _f.write(r"\caption{" + _caption_lt + r"}\label{tab:grille_poids}\\" + "\n")
    _f.write(r"\toprule" + "\n")
    _f.write(" & ".join(_headers_lt) + r" \\" + "\n")
    _f.write(r"\midrule" + "\n")
    _f.write(r"\endfirsthead" + "\n")
    _f.write(r"\multicolumn{" + str(_n_cols_lt)
             + r"}{l}{\textit{(suite du tableau \ref{tab:grille_poids})}}\\" + "\n")
    _f.write(r"\toprule" + "\n")
    _f.write(" & ".join(_headers_lt) + r" \\" + "\n")
    _f.write(r"\midrule" + "\n")
    _f.write(r"\endhead" + "\n")
    _f.write(r"\midrule" + "\n")
    _f.write(r"\multicolumn{" + str(_n_cols_lt)
             + r"}{r}{\textit{(suite à la page suivante)}}\\" + "\n")
    _f.write(r"\endfoot" + "\n")
    _f.write(r"\bottomrule" + "\n")
    _f.write(r"\endlastfoot" + "\n")
    for _ligne_lt in _lignes_lt:
        _f.write(_ligne_lt + r" \\" + "\n")
    _f.write(r"\end{longtable}" + "\n")
    # Note hors du longtable ; fenêtre de calibration calculée (mêmes bornes
    # que le message « Calibration de la grille de poids » plus haut)
    # \vspace : annule le \parskip de la classe (18bp), sinon la note est détachée du tableau
    # \nointerlineskip : pas d'interligne du texte courant (1,5) entre le tableau et la note
    _f.write(r"\vspace{\dimexpr 2pt-\parskip\relax}{\centering\nointerlineskip"
             r"\begin{minipage}{\largeurnotetab}\setstretch{1}\footnotesize "
             f"\\textit{{Note :}} Indicateurs calculés de {int(VAEMP_REF['Annee'].min())} "
             f"à {int(VAEMP_REF['Annee'].max())} entre la somme des cinq mines et la VAEMP "
             r"(éq.~\eqref{eq:optim_poids}) ; RMSE et MAE en millions de dollars de 2017 ; "
             r"Corr : corrélation de Pearson.\end{minipage}\par}" + "\n")
    _f.write(r"\setlength{\LTpost}{\bigskipamount}" + "\n")   # valeur par défaut de longtable

print(f"\nTableau des poids exporte : {output_poids}")

#%% GRAPHIQUE SCORE

# ============================================================
# GRAPHIQUE  : Serie temporelle  VAEMP vs PIB predit
#               Panneau superieur : niveaux  |  inferieur : residus
# ============================================================
# NB : a 4 mines, best_r2 == best_rmse (meme combinaison 0/0.3/0.7), donc la
# courbe "Meilleur R2" ferait doublon -> retiree (a revalider a 5 mines, Goose
# incluse : voir best_rmse / best_r2 imprimes plus haut). La region quasi optimale
# est plutot tracee comme bande ombree (voir _reg_df plus bas), et les poids
# "egaux" sont corriges en vrai equipondere (1/3, 1/3, 1/3).
_we_eq = round(1.0 / 3.0, 3)                       # 0.333
series_to_plot = [
    {
        'label': (f"Optimum  "
                  f"($w_p$={_fr(best_rmse['w_prod'], 1)} ; $w_v$={_fr(best_rmse['w_viirs'], 1)} ;"
                  f" $w_e$={_fr(best_rmse['w_empl'], 1)})"),
        'wp': best_rmse['w_prod'], 'wv': best_rmse['w_viirs'], 'we': best_rmse['w_empl'],
        'ls': '-',  'lw': 2.2, 'marker': 's', 'color': '#e41a1c',
    },
    {
        'label': "Équipondéré  ($w_p = w_v = w_e = 1/3$)",
        'wp': _we_eq, 'wv': _we_eq, 'we': round(1.0 - 2.0 * _we_eq, 3),
        'ls': ':',  'lw': 1.6, 'marker': 'o', 'color': '#984ea3',
    },
    {
        'label': "Variante  ($w_p$=0,3 ; $w_v$=0,4 ; $w_e$=0,3)",
        'wp': 0.3, 'wv': 0.4, 'we': 0.3,
        'ls': '-.', 'lw': 1.5, 'marker': 'D', 'color': '#4daf4a',
    },
]

plt.rcParams.update({
    'font.size': 11, 'font.family': 'serif',
    'axes.labelsize': 12, 'axes.titlesize': 12,
    'legend.fontsize': 9,  'figure.titlesize': 13,
    'axes.grid': True, 'grid.alpha': 0.3,
})

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(13, 9),
    gridspec_kw={'height_ratios': [2.5, 1]},
    sharex=True
)
#fig.suptitle(
#    "Sensibilite aux poids du Score pondere\n"
#    "PIB minier estime (5 mines) vs Valeur Ajoutee de l'Extraction Miniere"
#    " et des activites de soutien (VAEMP)",
#    fontsize=13, fontweight='bold', y=0.99
#)

vaemp_ann  = VAEMP_REF['Annee'].astype(int).values
vaemp_vals = VAEMP_REF['VAEMP_EN'].values

ax1.plot(vaemp_ann, vaemp_vals, 'k-o', lw=2.5, ms=6, zorder=5,
         label='VAEMP officielle (Statistique Canada)')

# Bande = enveloppe [min ; max] des combinaisons de la region quasi optimale
# (remplace l'ancienne courbe "Meilleur R2" redondante ; illustre que
#  l'optimum n'est pas ponctuel mais une region plate a <= 2 % du RMSE min).
_reg_curves = []
for _, _rw in REGION_QOPT.iterrows():
    _pib_r = compute_pib_5mines(TABLEAU_MINE_SCORE, mines_list_5,
                                _rw['w_prod'], _rw['w_viirs'], _rw['w_empl'])
    _pib_r = _pib_r.merge(VAEMP_REF[['Annee']], on='Annee').sort_values('Annee')
    _reg_curves.append(_pib_r.set_index('Annee')['PIB_5mines'])
if _reg_curves:
    _reg_df = pd.concat(_reg_curves, axis=1)
    ax1.fill_between(_reg_df.index, _reg_df.min(axis=1), _reg_df.max(axis=1),
                     color='#e41a1c', alpha=0.15, zorder=1,
                     label=f"Région quasi optimale (RMSE ≤ min. + {_fr(100 * _TOL_QOPT)} %)")

for s in series_to_plot:
    pib_df = compute_pib_5mines(TABLEAU_MINE_SCORE, mines_list_5, s['wp'], s['wv'], s['we'])
    pib_df = pib_df.merge(VAEMP_REF[['Annee']], on='Annee').sort_values('Annee')
    ax1.plot(pib_df['Annee'], pib_df['PIB_5mines'],
             linestyle=s['ls'], lw=s['lw'], color=s['color'],
             marker=s['marker'], ms=5, label=s['label'])
    vaemp_align = (VAEMP_REF.set_index('Annee')['VAEMP_EN']
                   .reindex(pib_df['Annee'].values))
    resid = pib_df['PIB_5mines'].values - vaemp_align.values
    ax2.plot(pib_df['Annee'], resid,
             linestyle=s['ls'], lw=1.2, color=s['color'],
             marker=s['marker'], ms=4)

ax2.axhline(0, color='k', lw=1.5, linestyle='-')
ax2.fill_between(vaemp_ann, 0, 0)

ax1.set_ylabel('Valeur ajoutée minière (M$ CAD 2017)', fontsize=11)
ax1.legend(loc='upper left', framealpha=0.9)
ax1.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, _: _fr(x)))

ax2.set_ylabel('Résidu\n(Prédit $-$ VAEMP)', fontsize=10)
ax2.set_xlabel('Année', fontsize=11)
ax2.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, _: _fr(x)))
ax2.set_xticks(range(int(vaemp_ann.min()), int(vaemp_ann.max()) + 1))
ax2.set_xticklabels(
    range(int(vaemp_ann.min()), int(vaemp_ann.max()) + 1),
    rotation=45, ha='right')

plt.tight_layout()
fig1_path = os.path.join(fig_dir, "sensibilite_poids_score.png")
plt.savefig(fig1_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Figure 1 enregistree : {fig1_path}")
plt.show()

#%% MODELE DONNEES DE LUMINOSITES
################################################################################

TABLE_VAOA_DN = DONNEES_NUNAVUT[['Annee', 'VAOA_EN', 'SAMP_EN', 'PIB_EN','VAF_EN','GPMB_O', 'GPM_O', 'GPHB_O', 'GPNV_O','POR_CA','IPB_T']].copy()

TABLE_DN_VAOA_SAM = (
    TABLE_DN_MINE_SUM
    .merge(TABLE_VAOA_DN, on='Annee', how='inner')
)
TABLE_DN_VAOA_SAM['Act_MB'] = (
    TABLE_DN_VAOA_SAM['Annee'].between(2005, 2024).astype(int)
)
TABLE_DN_VAOA_SAM['Act_HB'] = (
    TABLE_DN_VAOA_SAM['Annee'].between(2005, 2024).astype(int)
)
TABLE_DN_VAOA_SAM['Act_MEL'] = (
    TABLE_DN_VAOA_SAM['Annee'].between(2005, 2024).astype(int)
)
TABLE_DN_VAOA_SAM['Act_BAF'] = (
    TABLE_DN_VAOA_SAM['Annee'].between(2005, 2024).astype(int)
)
TABLE_DN_VAOA_SAM['Act_BR'] = (
    TABLE_DN_VAOA_SAM['Annee'].between(2005, 2024).astype(int)
)

# Années de PRODUCTION effective (lues dans les données physiques) -> pour la VAOA
TABLE_DN_VAOA_SAM['Prod_MBK'] = (TABLE_DN_VAOA_SAM['GPMB_O'].fillna(0) > 0).astype(int)
TABLE_DN_VAOA_SAM['Prod_MEL'] = (TABLE_DN_VAOA_SAM['GPM_O'].fillna(0)  > 0).astype(int)
TABLE_DN_VAOA_SAM['Prod_HB']  = (TABLE_DN_VAOA_SAM['GPHB_O'].fillna(0) > 0).astype(int)
TABLE_DN_VAOA_SAM['Prod_BAF'] = (TABLE_DN_VAOA_SAM['IPB_T'].fillna(0)  > 0).astype(int)

# C5 : exposant beta estimé par la régression territoriale (l. 2749)
beta_DN = float(MODEL_LOG_PIB_DN_PH.params['Log_VIIRS_SUM_RESAMPL'])
print(f"  beta (cle de luminosite) = {beta_DN:.4f}")


_w_MBK = TABLE_DN_VAOA_SAM['Mine_Meadowbank'].clip(lower=0)**beta_DN * TABLE_DN_VAOA_SAM['Prod_MBK']
_w_MEL = TABLE_DN_VAOA_SAM['Mine_Meliadine'].clip(lower=0)**beta_DN  * TABLE_DN_VAOA_SAM['Prod_MEL']
_w_HB  = TABLE_DN_VAOA_SAM['Mine_Hope_Bay'].clip(lower=0)**beta_DN   * TABLE_DN_VAOA_SAM['Prod_HB']
TABLE_DN_VAOA_SAM['Total_DN_VAOA'] = _w_MBK + _w_MEL + _w_HB

_ok = TABLE_DN_VAOA_SAM['Total_DN_VAOA'] > 0
TABLE_DN_VAOA_SAM['Share_VAOA_DN_MBK'] = np.where(_ok, _w_MBK / TABLE_DN_VAOA_SAM['Total_DN_VAOA'], np.nan)
TABLE_DN_VAOA_SAM['Share_VAOA_DN_MEL'] = np.where(_ok, _w_MEL / TABLE_DN_VAOA_SAM['Total_DN_VAOA'], np.nan)
TABLE_DN_VAOA_SAM['Share_VAOA_DN_HB']  = np.where(_ok, _w_HB  / TABLE_DN_VAOA_SAM['Total_DN_VAOA'], np.nan)

# ── VAOA allouée par mine (M$ CAD, dollars enchaînés 2017) ───────────────────
TABLE_DN_VAOA_SAM['VAOA_DN_MBK'] = TABLE_DN_VAOA_SAM['Share_VAOA_DN_MBK'] * TABLE_DN_VAOA_SAM['VAOA_EN']
TABLE_DN_VAOA_SAM['VAOA_DN_MEL'] = TABLE_DN_VAOA_SAM['Share_VAOA_DN_MEL'] * TABLE_DN_VAOA_SAM['VAOA_EN']

TABLE_DN_VAOA_SAM['VAOA_DN_HB'] = TABLE_DN_VAOA_SAM['Share_VAOA_DN_HB'] * TABLE_DN_VAOA_SAM['VAOA_EN']
#TABLE_DN_VAOA_SAM['SAM_BAF'] = TABLE_DN_VAOA_SAM['Share_SAM_BAF'] * TABLE_DN_VAOA_SAM['SAMP_EN']

# ── Part en % de la VAOA totale ──────────────────────────────────────────────
TABLE_DN_VAOA_SAM['TX_VAOA_DN_MBK'] = TABLE_DN_VAOA_SAM['Share_VAOA_DN_MBK'] * 100

TABLE_DN_VAOA_SAM['TX_VAOA_DN_MEL'] = TABLE_DN_VAOA_SAM['Share_VAOA_DN_MEL'] * 100
TABLE_DN_VAOA_SAM['TX_VAOA_DN_HB'] = TABLE_DN_VAOA_SAM['Share_VAOA_DN_HB'] * 100

#TABLE_DN_VAOA_SAM['TX_SAM_BAF'] = TABLE_DN_VAOA_SAM['Share_SAM_BAF'] * 100

TABLE_DN_VAOA_SAM['Total_TX'] = TABLE_DN_VAOA_SAM['TX_VAOA_DN_HB'] + TABLE_DN_VAOA_SAM['TX_VAOA_DN_MEL'] + TABLE_DN_VAOA_SAM['TX_VAOA_DN_MBK']



# Allocation Soutient Luminosit



_s_MBK = TABLE_DN_VAOA_SAM['Mine_Meadowbank'].clip(lower=0)**beta_DN * TABLE_DN_VAOA_SAM['Act_MB']
_s_MEL = TABLE_DN_VAOA_SAM['Mine_Meliadine'].clip(lower=0)**beta_DN  * TABLE_DN_VAOA_SAM['Act_MEL']
_s_HB  = TABLE_DN_VAOA_SAM['Mine_Hope_Bay'].clip(lower=0)**beta_DN   * TABLE_DN_VAOA_SAM['Act_HB']
_s_BAF = TABLE_DN_VAOA_SAM['Mine_Baffinland'].clip(lower=0)**beta_DN * TABLE_DN_VAOA_SAM['Act_BAF']
_s_BR = TABLE_DN_VAOA_SAM['Mine_Goose'].clip(lower=0)**beta_DN * TABLE_DN_VAOA_SAM['Act_BR']

TABLE_DN_VAOA_SAM['Total_DN'] = _s_MBK + _s_MEL + _s_HB + _s_BAF + _s_BR     # 5 mines, activité, beta
_ok = TABLE_DN_VAOA_SAM['Total_DN'] > 0
TABLE_DN_VAOA_SAM['Share_SAM_DN_MBK'] = np.where(_ok, _s_MBK / TABLE_DN_VAOA_SAM['Total_DN'], np.nan)
TABLE_DN_VAOA_SAM['Share_SAM_DN_MEL'] = np.where(_ok, _s_MEL / TABLE_DN_VAOA_SAM['Total_DN'], np.nan)
TABLE_DN_VAOA_SAM['Share_SAM_DN_HB']  = np.where(_ok, _s_HB  / TABLE_DN_VAOA_SAM['Total_DN'], np.nan)
TABLE_DN_VAOA_SAM['Share_SAM_DN_BAF'] = np.where(_ok, _s_BAF / TABLE_DN_VAOA_SAM['Total_DN'], np.nan)
TABLE_DN_VAOA_SAM['Share_SAM_DN_BR'] = np.where(_ok, _s_BR / TABLE_DN_VAOA_SAM['Total_DN'], np.nan)


# ── VAOA allouée par mine (M$ CAD, dollars enchaînés 2017) ───────────────────
TABLE_DN_VAOA_SAM['SAM_DN_MBK'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_MBK'] * TABLE_DN_VAOA_SAM['SAMP_EN']
TABLE_DN_VAOA_SAM['SAM_DN_MEL'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_MEL'] * TABLE_DN_VAOA_SAM['SAMP_EN']

TABLE_DN_VAOA_SAM['SAM_DN_HB'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_HB'] * TABLE_DN_VAOA_SAM['SAMP_EN']
TABLE_DN_VAOA_SAM['SAM_DN_BAF'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_BAF'] * TABLE_DN_VAOA_SAM['SAMP_EN']
TABLE_DN_VAOA_SAM['SAM_DN_BR'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_BR'] * TABLE_DN_VAOA_SAM['SAMP_EN']

# ── Part en % de la VAOA totale ──────────────────────────────────────────────
TABLE_DN_VAOA_SAM['TX_SAM_DN_MBK'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_MBK'] * 100

TABLE_DN_VAOA_SAM['TX_SAM_DN_MEL'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_MEL'] * 100
TABLE_DN_VAOA_SAM['TX_SAM_DN_HB'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_HB'] * 100
TABLE_DN_VAOA_SAM['TX_SAM_DN_BR'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_BR'] * 100

TABLE_DN_VAOA_SAM['TX_SAM_DN_BAF'] = TABLE_DN_VAOA_SAM['Share_SAM_DN_BAF'] * 100

TABLE_DN_VAOA_SAM['Total_DN_TX'] = TABLE_DN_VAOA_SAM['TX_SAM_DN_BAF'] + TABLE_DN_VAOA_SAM['TX_SAM_DN_HB'] + TABLE_DN_VAOA_SAM['TX_SAM_DN_MEL'] + TABLE_DN_VAOA_SAM['TX_SAM_DN_MBK'] + TABLE_DN_VAOA_SAM['TX_SAM_DN_BR'] 

# Modele Final

TABLE_DN_VAOA_SAM['PIB_MEL_DN'] = TABLE_DN_VAOA_SAM['SAM_DN_MEL'] + TABLE_DN_VAOA_SAM['VAOA_DN_MEL'].fillna(0)
TABLE_DN_VAOA_SAM['PIB_MBK_DN'] = TABLE_DN_VAOA_SAM['SAM_DN_MBK'] + TABLE_DN_VAOA_SAM['VAOA_DN_MBK'].fillna(0)
TABLE_DN_VAOA_SAM['PIB_HB_DN'] = TABLE_DN_VAOA_SAM['SAM_DN_HB'] + TABLE_DN_VAOA_SAM['VAOA_DN_HB'].fillna(0)
TABLE_DN_VAOA_SAM['PIB_BAF_DN'] = TABLE_DN_VAOA_SAM['SAM_DN_BAF'] + TABLE_DN_VAOA_SAM['VAF_EN']
TABLE_DN_VAOA_SAM['PIB_BR_DN'] = TABLE_DN_VAOA_SAM['SAM_DN_BR']


TABLE_DN_VAOA_SAM['TX_PIB_MEL_DN'] = (TABLE_DN_VAOA_SAM['PIB_MEL_DN'] / TABLE_DN_VAOA_SAM['PIB_EN'])*100
TABLE_DN_VAOA_SAM['TX_PIB_MBK_DN'] = (TABLE_DN_VAOA_SAM['PIB_MBK_DN'] / TABLE_DN_VAOA_SAM['PIB_EN'])*100
TABLE_DN_VAOA_SAM['TX_PIB_HB_DN'] = (TABLE_DN_VAOA_SAM['PIB_HB_DN'] / TABLE_DN_VAOA_SAM['PIB_EN'])*100
TABLE_DN_VAOA_SAM['TX_PIB_BAF_DN'] = (TABLE_DN_VAOA_SAM['PIB_BAF_DN'] / TABLE_DN_VAOA_SAM['PIB_EN'])*100
TABLE_DN_VAOA_SAM['TX_PIB_BR_DN'] = (TABLE_DN_VAOA_SAM['PIB_BR_DN'] / TABLE_DN_VAOA_SAM['PIB_EN'])*100

TABLE_DN_VAOA_SAM['Total_TX_PIB_DN'] = TABLE_DN_VAOA_SAM['TX_PIB_MEL_DN'] + TABLE_DN_VAOA_SAM['TX_PIB_MBK_DN'] + TABLE_DN_VAOA_SAM['TX_PIB_HB_DN'] + TABLE_DN_VAOA_SAM['TX_PIB_BAF_DN'] + TABLE_DN_VAOA_SAM['TX_PIB_BR_DN']

# Restriction du modèle Luminosité : démarre en 2009
# Même borne basse que les modèles Emploi et StatCan. Avant 2009 la clé
# lumineuse est dégénérée : les cinq mines portent le plancher de la
# conversion DMSP vers VIIRS et se partagent le soutien à parts quasi égales
# (Goose reçoit 9,9 M$ en 2006 alors que le site est vierge), tandis que
# l'exploration réelle des autres sites n'émet aucune lumière détectable.
# L'année 2024 est CONSERVÉE : seul ce modèle la couvre (effectifs arrêtés en
# 2023, DI 2024 neutralisées) ; elle est à présenter comme un prolongement
# hors fenêtre de comparaison.
_dn_mask_pre2009 = TABLE_DN_VAOA_SAM['Annee'] < 2009
_dn_cols_to_mask = [
    'PIB_MEL_DN', 'PIB_MBK_DN', 'PIB_HB_DN', 'PIB_BAF_DN', 'PIB_BR_DN',
    'TX_PIB_MEL_DN', 'TX_PIB_MBK_DN', 'TX_PIB_HB_DN', 'TX_PIB_BAF_DN', 'TX_PIB_BR_DN',
    'Total_TX_PIB_DN',
]
TABLE_DN_VAOA_SAM.loc[_dn_mask_pre2009, _dn_cols_to_mask] = np.nan

# ── Publication du modèle Luminosité sur 2005-2024 ───────────────────────────
# Les années 2005-2008 ne sont publiées que dans les sorties propres au modèle :
# tableau_pib_mines_Luminosite (et ses exports Excel), tableaux de répartition
# tableau_VAOA_Luminosite / tableau_SAMP_Luminosite et figure PIB_mine_Luminosite.
# TABLE_DN_VAOA_SAM, donc TABLE_COMP, les comparaisons, l'ensemble, la
# validation et la réconciliation, restent bornés à 2009-2024.
# Sur 2005-2008, deux mines extérieures au panel, actives selon PHASES_MINES,
# entrent dans les clés DN^beta : Jericho (diamants ; exploration en 2005,
# production 2006-2008) dans celle du SAMP, et Lupin (or ; production jusqu'en
# 2005) dans celles du SAMP et de la VAOA, dont elle est en 2005 la seule
# productrice. Sans elles, le soutien de 2006-2007 serait réparti à parts quasi
# égales entre les cinq sites, tous au plancher de la conversion DMSP. Leurs
# parts ne sont pas publiées : le total des cinq mines est alors inférieur à A_t.
ANNEE_DEB_PUB_LUM = 2005
ANNEE_FIN_PUB_HP = 2008          # dernière année avant la fenêtre du modèle

def _annees_phase_lum(_nom, _phases=('exploration', 'production')):
    """Années de ANNEE_DEB_PUB_LUM à ANNEE_FIN_PUB_HP où le site figure au
    calendrier PHASES_MINES dans l'une des phases demandées."""
    _ans = set()
    for _p in PHASES_MINES[_nom]:
        if _p['phase'] not in _phases:
            continue
        _f = _p['fin'] if _p['fin'] is not None else ANNEE_FIN_PUB_HP
        _ans |= set(range(max(_p['debut'], ANNEE_DEB_PUB_LUM), min(_f, ANNEE_FIN_PUB_HP) + 1))
    return sorted(_ans)

# Mines hors panel : colonne de luminosité, années dans la clé du SAMP, années
# de production d'or (clé de la VAOA)
_HP_LUM = {
    'Jericho': {'col': 'Jericho_Diamond_Mine', 'samp': _annees_phase_lum('Jericho'), 'vaoa': []},
    'Lupin':   {'col': 'Mine_Lupin',           'samp': _annees_phase_lum('Lupin'),
                'vaoa': _annees_phase_lum('Lupin', ('production',))},
}
for _nom_hp, _d_hp in _HP_LUM.items():
    assert _d_hp['col'] in TABLE_DN_VAOA_SAM.columns, f"luminosité de {_nom_hp} absente de TABLE_DN_VAOA_SAM"

_lp = TABLE_DN_VAOA_SAM[TABLE_DN_VAOA_SAM['Annee'].between(ANNEE_DEB_PUB_LUM, ANNEE_FIN_PUB_HP)].copy()
def _dn_beta(_col):
    return _lp[_col].fillna(0).clip(lower=0)**beta_DN

# Clé de la VAOA : mines d'or du panel en production + Lupin
_lv_w = {'MBK': _dn_beta('Mine_Meadowbank') * _lp['Prod_MBK'],
         'MEL': _dn_beta('Mine_Meliadine')  * _lp['Prod_MEL'],
         'HB':  _dn_beta('Mine_Hope_Bay')   * _lp['Prod_HB']}
_lv_hp = {_n: _dn_beta(_d['col']) * _lp['Annee'].isin(_d['vaoa']).astype(int) for _n, _d in _HP_LUM.items()}
_lv_tot = sum(_lv_w.values()) + sum(_lv_hp.values())
_lv_ok = _lv_tot > 0
for _sf, _w in _lv_w.items():
    _lp[f'Share_VAOA_DN_{_sf}'] = np.where(_lv_ok, _w / _lv_tot, np.nan)
    _lp[f'VAOA_DN_{_sf}'] = _lp[f'Share_VAOA_DN_{_sf}'] * _lp['VAOA_EN']
    _lp[f'TX_VAOA_DN_{_sf}'] = _lp[f'Share_VAOA_DN_{_sf}'] * 100
_lp['VAOA_DN_HP'] = np.where(_lv_ok, sum(_lv_hp.values()) / _lv_tot, np.nan) * _lp['VAOA_EN']

# Clé du SAMP : cinq mines du panel + Jericho et Lupin les années où ils sont actifs
_ls_w = {'MBK': _dn_beta('Mine_Meadowbank') * _lp['Act_MB'],
         'MEL': _dn_beta('Mine_Meliadine')  * _lp['Act_MEL'],
         'HB':  _dn_beta('Mine_Hope_Bay')   * _lp['Act_HB'],
         'BAF': _dn_beta('Mine_Baffinland') * _lp['Act_BAF'],
         'BR':  _dn_beta('Mine_Goose')      * _lp['Act_BR']}
_ls_hp = {_n: _dn_beta(_d['col']) * _lp['Annee'].isin(_d['samp']).astype(int) for _n, _d in _HP_LUM.items()}
_ls_tot = sum(_ls_w.values()) + sum(_ls_hp.values())
_ls_ok = _ls_tot > 0
for _sf, _w in _ls_w.items():
    _lp[f'Share_SAM_DN_{_sf}'] = np.where(_ls_ok, _w / _ls_tot, np.nan)
    _lp[f'SAM_DN_{_sf}'] = _lp[f'Share_SAM_DN_{_sf}'] * _lp['SAMP_EN']
    _lp[f'TX_SAM_DN_{_sf}'] = _lp[f'Share_SAM_DN_{_sf}'] * 100
for _n, _w in _ls_hp.items():
    _lp[f'SAM_DN_HP_{_n}'] = np.where(_ls_ok, _w / _ls_tot, np.nan) * _lp['SAMP_EN']

# Composition identique à celle du modèle
_lp['PIB_MEL_DN'] = _lp['SAM_DN_MEL'] + _lp['VAOA_DN_MEL'].fillna(0)
_lp['PIB_MBK_DN'] = _lp['SAM_DN_MBK'] + _lp['VAOA_DN_MBK'].fillna(0)
_lp['PIB_HB_DN']  = _lp['SAM_DN_HB']  + _lp['VAOA_DN_HB'].fillna(0)
_lp['PIB_BAF_DN'] = _lp['SAM_DN_BAF'] + _lp['VAF_EN']
_lp['PIB_BR_DN']  = _lp['SAM_DN_BR']
for _sf in ['MEL', 'MBK', 'HB', 'BAF', 'BR']:
    _lp[f'TX_PIB_{_sf}_DN'] = _lp[f'PIB_{_sf}_DN'] / _lp['PIB_EN'] * 100

# VAOA effectivement allouée (panel + hors panel) : sert à repérer la VAOA non allouée
_lp['VAOA_ALLOUEE'] = (_lp[['VAOA_DN_MBK', 'VAOA_DN_MEL', 'VAOA_DN_HB']].sum(axis=1, min_count=1)
                       .fillna(0) + _lp['VAOA_DN_HP'].fillna(0))
_post = TABLE_DN_VAOA_SAM[TABLE_DN_VAOA_SAM['Annee'] > ANNEE_FIN_PUB_HP].copy()
_post['VAOA_ALLOUEE'] = _post[['VAOA_DN_MBK', 'VAOA_DN_MEL', 'VAOA_DN_HB']].sum(axis=1, min_count=1).fillna(0)

_cols_pub_lum = (['Annee', 'VAOA_EN', 'SAMP_EN', 'VAOA_ALLOUEE']
                 + [f'{p}_{sf}' for sf in ['MBK', 'MEL', 'HB'] for p in ('VAOA_DN', 'TX_VAOA_DN')]
                 + [f'{p}_{sf}' for sf in ['MBK', 'MEL', 'HB', 'BAF', 'BR'] for p in ('SAM_DN', 'TX_SAM_DN')]
                 + [f'PIB_{sf}_DN' for sf in ['MEL', 'MBK', 'HB', 'BAF', 'BR']]
                 + [f'TX_PIB_{sf}_DN' for sf in ['MEL', 'MBK', 'HB', 'BAF', 'BR']])
TABLE_DN_LUM_PUB = (pd.concat([_lp[_cols_pub_lum], _post[_cols_pub_lum]], ignore_index=True)
                    .sort_values('Annee').reset_index(drop=True))

_PUB_LUM_VAOA_NA = _lp.loc[(_lp['VAOA_EN'].fillna(0) - _lp['VAOA_ALLOUEE']) > 1e-9, ['Annee', 'VAOA_EN']].copy()
print("\n  Publication Luminosité 2005-2008 — parts des mines hors panel (M$, non publiées) :")
print(_lp[['Annee'] + [f'SAM_DN_HP_{_n}' for _n in _HP_LUM] + ['VAOA_DN_HP']].round(2).to_string(index=False))

# ── Tableau Luminosité 2005-2008 : cinq mines, mines hors panel et VAD ────────
# Seul le modèle Luminosité est publié avant 2009. Ce tableau donne, pour ces
# années, la répartition complète de la valeur ajoutée minière : les cinq mines
# du panel, les mines hors panel (Lupin : soutien et VAOA ; Jericho : soutien),
# et la valeur ajoutée diamantifère (VAD), hors de l'agrégat A_t, attribuée en
# totalité à Jericho, seule mine de diamants. Le total est égal à VAEMP_EN
# (VAOA + VAF + VAD + SAMP), ce que vérifie l'assertion ci-dessous.
_VAD_EN = (pd.to_numeric(DONNEES_NUNAVUT['VAD'], errors='coerce')
           / DONNEES_NUNAVUT['IPCAJUSTE']).set_axis(DONNEES_NUNAVUT['Annee'])
_tab_hp = _lp[['Annee']].copy()
for _sf, _nom in [('MBK', 'Meadowbank'), ('MEL', 'Meliadine'), ('HB', 'Hope Bay'),
                  ('BAF', 'Baffinland'), ('BR', 'Goose')]:
    _tab_hp[_nom] = _lp[f'PIB_{_sf}_DN'].values
_tab_hp['Lupin'] = (_lp['SAM_DN_HP_Lupin'].fillna(0) + _lp['VAOA_DN_HP'].fillna(0)).values
_tab_hp['Jericho'] = _lp['SAM_DN_HP_Jericho'].fillna(0).values
_tab_hp['VAD'] = _tab_hp['Annee'].map(_VAD_EN).fillna(0).values
_cols_hp_val = ['Meadowbank', 'Meliadine', 'Hope Bay', 'Baffinland', 'Goose', 'Lupin', 'Jericho', 'VAD']
_tab_hp['Total'] = _tab_hp[_cols_hp_val].sum(axis=1)
_tab_hp['TX_Total'] = _tab_hp['Total'] / _lp['PIB_EN'].values * 100
_vaemp_hp = _tab_hp['Annee'].map(DONNEES_NUNAVUT.set_index('Annee')['VAEMP_EN'])
assert np.allclose(_tab_hp['Total'], _vaemp_hp, atol=0.05), \
    "tableau Luminosité 2005-2008 : le total ne reproduit pas VAEMP_EN"

def _fmt_hp(_v):
    return f"{_v:,.1f}".replace(',', ' ').replace('.', '{,}').replace(' ', '\\,')

_an_hp_deb, _an_hp_fin = int(_tab_hp['Annee'].min()), int(_tab_hp['Annee'].max())
_lig_hp = [
    r'\begin{table}[htbp]',
    r'  \centering',
    r'  \footnotesize',
    r'  \setlength{\tabcolsep}{4pt}',
    r'  \caption{Modèle Luminosité : répartition de la valeur ajoutée minière entre les cinq mines et les mines '
    r'hors panel, ' + f'{_an_hp_deb}--{_an_hp_fin}' + r' (M\$ CAD 2017)}',
    r'  \label{tab:lum_hors_panel}',
    r'  \begin{tabular}{l' + 'r' * (len(_cols_hp_val) + 2) + '}',
    r'    \hline\hline',
    r'    Année & ' + ' & '.join(_cols_hp_val) + r' & Total & \% PIB \\',
    r'    \hline',
]
for _, _r in _tab_hp.iterrows():
    _lig_hp.append('    ' + str(int(_r['Annee'])) + ' & '
                   + ' & '.join(_fmt_hp(_r[c]) for c in _cols_hp_val)
                   + ' & ' + _fmt_hp(_r['Total']) + ' & ' + _fmt_hp(_r['TX_Total']) + r' \\')
_lig_hp += [
    r'    \hline\hline',
    r'  \end{tabular}',
    r'  \begin{minipage}{\linewidth}\setstretch{1}\vspace{2pt}\footnotesize',
    r'  \textit{Note :} Lupin et Jericho, mines hors panel, reçoivent leur part du SAMP selon la clé '
    r'lumineuse ; Lupin reçoit en outre la VAOA de ' + _plages_annees(_HP_LUM['Lupin']['vaoa']) + r'. '
    r"VAD : valeur ajoutée diamantifère, hors de l'agrégat $A_t$, attribuée en totalité à Jericho. "
    r'Le total est égal à la VAEMP.',
    r'  \end{minipage}',
    r'\end{table}',
]
_tex_hp = os.path.join(tab_dir, 'tableau_luminosite_hors_panel.tex')
with open(_tex_hp, 'w', encoding='utf-8') as _f:
    _f.write('\n'.join(_lig_hp) + '\n')
_tab_hp.round(4).to_excel(os.path.join(tab_dir, 'tableau_luminosite_hors_panel.xlsx'), index=False)
print(f"\n  Modèle Luminosité {_an_hp_deb}-{_an_hp_fin} — cinq mines, mines hors panel et VAD (M$ CAD 2017) :")
print(_tab_hp.round(2).to_string(index=False))
print(f"  ✔ LaTeX sauvegardé : {_tex_hp}")



# ══════════════════════════════════════════════════════════════════════════════
# TABLEAUX DE RÉPARTITION — MODÈLE LUMINOSITÉ (même format que le modèle StatCan)
# ══════════════════════════════════════════════════════════════════════════════
# VAOA : mines d'or productrices, clé = DN^beta ; SAMP : cinq mines, clé = DN^beta.
# Fenêtre de publication (à partir de 2005) jusqu'à la dernière année de SAMP_EN ;
# sur 2005-2008, les clés incluent les mines hors panel (voir TABLE_DN_LUM_PUB).
_rep_lum = TABLE_DN_LUM_PUB[(TABLE_DN_LUM_PUB['Annee'] >= ANNEE_DEB_PUB_LUM)
                            & TABLE_DN_LUM_PUB['SAMP_EN'].notna()].sort_values('Annee').reset_index(drop=True)
_an_lum_deb, _an_lum_fin = int(_rep_lum['Annee'].min()), int(_rep_lum['Annee'].max())

_rep_lum['Total_VAOA_DN'] = _rep_lum[['VAOA_DN_MBK', 'VAOA_DN_MEL', 'VAOA_DN_HB']].sum(axis=1, min_count=1)
_rep_lum['Total_TX_VAOA_DN'] = _rep_lum[['TX_VAOA_DN_MBK', 'TX_VAOA_DN_MEL', 'TX_VAOA_DN_HB']].sum(axis=1, min_count=1)
_rep_lum['Total_SAM_DN'] = _rep_lum[['SAM_DN_MBK', 'SAM_DN_MEL', 'SAM_DN_HB',
                                     'SAM_DN_BAF', 'SAM_DN_BR']].sum(axis=1, min_count=1)
_rep_lum['Total_TX_SAM_DN'] = _rep_lum[['TX_SAM_DN_MBK', 'TX_SAM_DN_MEL', 'TX_SAM_DN_HB',
                                        'TX_SAM_DN_BAF', 'TX_SAM_DN_BR']].sum(axis=1, min_count=1)

_lum_vaoa_na = _rep_lum.loc[(_rep_lum['VAOA_EN'].fillna(0) - _rep_lum['VAOA_ALLOUEE']) > 1e-9, 'Annee']
# Notes sur les mines hors panel (calculées à partir de _HP_LUM)
_ans_rep_lum = set(_rep_lum['Annee'].astype(int))
_txt_hp_vaoa_rep = ""
for _n, _d in _HP_LUM.items():
    _a = [a for a in _d['vaoa'] if a in _ans_rep_lum]
    if _a:
        _txt_hp_vaoa_rep += ("En " + _plages_annees(_a) + ", la VAOA revient à " + _n
                             + ", mine hors panel dont la part n'est pas reportée "
                             r"(tableau~\ref{tab:lum_hors_panel}). ")
# Mines hors panel présentes dans la clé du SAMP sur la fenêtre publiée (noms seuls)
_hp_noms_samp = [_n for _n, _d in _HP_LUM.items() if any(a in _ans_rep_lum for a in _d['samp'])]
_txt_hp_samp_rep = ((r"Un total inférieur à 100\,\% s'explique par la part, non reportée, des mines hors panel "
                     + " et ".join(_hp_noms_samp) + r" (tableau~\ref{tab:lum_hors_panel}). ")
                    if _hp_noms_samp else "")
_txt_lum_vaoa_na = (f"Aucune mine d'or productrice éclairée en {_plages_annees(_lum_vaoa_na)} : "
                    "la VAOA de ces années n'est pas allouée (« --- »). ") if len(_lum_vaoa_na) else ""
# Années sans mine d'or en production et à VAOA nulle : répartition non définie
# (« --- »), même règle que la note de tableau_VAOA_proportionnelle
_lum_vaoa_nulle = _rep_lum.loc[(_rep_lum['Annee'].map(DONNEES_NUNAVUT.set_index('Annee')['GPNV_O'])
                                .fillna(0) <= 0)
                               & (_rep_lum['VAOA_EN'].fillna(0) == 0)
                               & _rep_lum['Total_TX_VAOA_DN'].isna(), 'Annee']
_txt_lum_vaoa_nulle = ("« --- » : aucune mine d'or en production ; VAOA nulle, répartition non définie. "
                       if len(_lum_vaoa_nulle) else "")
# Parts nulles du SAMP (site non éclairé) : phrase affichée seulement si une part nulle existe
_txt_lum_samp_nul = ("Une valeur nulle signale une luminosité nulle du site. "
                     if _rep_lum[['TX_SAM_DN_MBK', 'TX_SAM_DN_MEL', 'TX_SAM_DN_HB',
                                  'TX_SAM_DN_BAF', 'TX_SAM_DN_BR']].eq(0).any().any() else "")

_cols_vaoa_lum = ['Annee', 'VAOA_EN',
                  'VAOA_DN_MBK', 'TX_VAOA_DN_MBK',
                  'VAOA_DN_MEL', 'TX_VAOA_DN_MEL',
                  'VAOA_DN_HB',  'TX_VAOA_DN_HB',
                  'Total_TX_VAOA_DN']
_cols_samp_lum = ['Annee', 'SAMP_EN',
                  'SAM_DN_MBK', 'TX_SAM_DN_MBK',
                  'SAM_DN_MEL', 'TX_SAM_DN_MEL',
                  'SAM_DN_HB',  'TX_SAM_DN_HB',
                  'SAM_DN_BAF', 'TX_SAM_DN_BAF',
                  'SAM_DN_BR',  'TX_SAM_DN_BR',
                  'Total_TX_SAM_DN']
print(f"\n===== Modèle Luminosité — VAOA allouée par mine (M$ CAD 2017), {_an_lum_deb}-{_an_lum_fin} =====")
print(_rep_lum[_cols_vaoa_lum].to_string(index=False, float_format=lambda x: f'{x:,.2f}'))
print(f"\n===== Modèle Luminosité — SAMP alloué par mine (M$ CAD 2017), {_an_lum_deb}-{_an_lum_fin} =====")
print(_rep_lum[_cols_samp_lum].to_string(index=False, float_format=lambda x: f'{x:,.2f}'))

_xl_rep_lum = os.path.join(tab_dir, 'tableau_repartition_Luminosite.xlsx')
with pd.ExcelWriter(_xl_rep_lum, engine='openpyxl') as _writer:
    _rep_lum[_cols_vaoa_lum].to_excel(_writer, sheet_name='VAOA_Luminosite', index=False)
    _rep_lum[_cols_samp_lum].to_excel(_writer, sheet_name='SAMP_Luminosite', index=False)
print(f"  ✔ Excel sauvegardé : {_xl_rep_lum}")

_pivot_mines_to_latex(
    _rep_lum,
    mines_def=[
        ('Meadowbank', 'VAOA_DN_MBK',   'TX_VAOA_DN_MBK'),
        ('Meliadine',  'VAOA_DN_MEL',   'TX_VAOA_DN_MEL'),
        ('Hope Bay',   'VAOA_DN_HB',    'TX_VAOA_DN_HB'),
        ('Total',      'Total_VAOA_DN', 'Total_TX_VAOA_DN'),
    ],
    caption=(r"Modèle Luminosité : allocation de la valeur ajoutée aurifère (VAOA) par mine d'or "
             r'--- valeurs en M\$~CAD~2017 et parts en~\%, ' + f'{_an_lum_deb}--{_an_lum_fin}'),
    label='tab:vaoa_luminosite',
    fichier='tableau_VAOA_Luminosite.tex',
    note=(r"\textit{Note :} \% : part de chaque mine d'or en production dans la VAOA de l'année, "
          r'au prorata de la clé lumineuse (éq.~\eqref{eq:cle_luminosite}). '
          + _txt_lum_vaoa_nulle + _txt_lum_vaoa_na + _txt_hp_vaoa_rep),
    decimals_m=2, decimals_p=1
)

_pivot_mines_to_latex(
    _rep_lum,
    mines_def=[
        ('Meadowbank', 'SAM_DN_MBK',   'TX_SAM_DN_MBK'),
        ('Meliadine',  'SAM_DN_MEL',   'TX_SAM_DN_MEL'),
        ('Hope Bay',   'SAM_DN_HB',    'TX_SAM_DN_HB'),
        ('Baffinland', 'SAM_DN_BAF',   'TX_SAM_DN_BAF'),
        ('Goose',      'SAM_DN_BR',    'TX_SAM_DN_BR'),
        ('Total',      'Total_SAM_DN', 'Total_TX_SAM_DN'),
    ],
    caption=(r'Modèle Luminosité : allocation du soutien aux activités minières (SAMP) par mine '
             r'--- valeurs en M\$~CAD~2017 et parts en~\%, ' + f'{_an_lum_deb}--{_an_lum_fin}'),
    label='tab:samp_luminosite',
    fichier='tableau_SAMP_Luminosite.tex',
    note=(r"\textit{Note :} \% : part de chaque mine dans le SAMP de l'année, au prorata de "
          r'la clé lumineuse (éq.~\eqref{eq:cle_luminosite}). '
          + _txt_lum_samp_nul + _txt_hp_samp_rep),
    decimals_m=2, decimals_p=1
)


#%% TABLEAU COMPARATIF PIB PAR MINE ET PAR MODELE 
###########################################################################################
#####   TABLEAU COMPARATIF PIB PAR MINE ET PAR MODELE -- Annee en ligne, Mine en colonne
#####   Chaque modele conserve sa propre plage de donnees disponibles
###########################################################################################

mines_list = ['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay', 'Mine_Baffinland', 'Mine_Goose']
mines_labels = {
    'Mine_Meadowbank': 'Meadowbank',
    'Mine_Meliadine':  'Meliadine',
    'Mine_Hope_Bay':   'Hope Bay',
    'Mine_Baffinland': 'Baffinland',
    'Mine_Goose':      'Goose',
}


# Plages reelles par methode :
#   Emploi   : POPULATION_DN_PIB_2009_2024  -> 2009-2024
#   OLS      : TABLE_VIIRS_MINE_2005_2024   -> 2005-2024
#   Chen     : TABLE_MINE_PIB_SEL           -> 2005-2024 (fenêtre de publication)
#   Score*   : TABLEAU_MINE_SCORE + best_rmse    -> 2009-2022  (meilleurs poids RMSE)
#   StatCan  : TABLE_DN_SAM (SAM + VAOA)    -> 2005-2024

# ============================================================
# 1. METHODE EMPLOI  (toute la plage de POPULATION_DN_PIB_2009_2024)
# ============================================================
cols_map = {
    'Mine_Meadowbank': ('PIB_MBK', 'TX_PIB_MBK'),
    'Mine_Meliadine':  ('PIB_MEL', 'TX_PIB_MEL'),
    'Mine_Hope_Bay':   ('PIB_HB',  'TX_PIB_HB'),
    'Mine_Baffinland': ('PIB_MR',  'TX_PIB_MR'),
    'Mine_Goose':      ('PIB_BR',  'TX_PIB_BR'),
}

rows_empl = []
for mine, (col_pib, col_tx) in cols_map.items():
    for _, row in POPULATION_DN_PIB_2009_2024.iterrows():
        rows_empl.append({
            'Annee':      int(row['Annee']),
            'Mine':       mine,
            'PIB_Emploi': pd.to_numeric(row[col_pib], errors='coerce'),
            'TX_Emploi':  pd.to_numeric(row[col_tx],  errors='coerce'),
        })
TABLE_EMPL_LONG = pd.DataFrame(rows_empl)

# ============================================================
# 2. METHODE LOG-OLS  (toute la plage 2005-2024)
# ============================================================
df_log_ols = TABLE_VIIRS_MINE_2005_2024[
    TABLE_VIIRS_MINE_2005_2024['Nom'].isin(mines_list)
][['Annee', 'Nom',
   'PRED_PIB_MINE_LOG',    'TX_PRED_PIB_MINE_LOG']].copy()

df_log_ols = df_log_ols.rename(columns={
    'Nom':                     'Mine',
    'PRED_PIB_MINE_LOG':       'PIB_OLS',
    'TX_PRED_PIB_MINE_LOG':    'TX_OLS',
})

# ============================================================
# 3. METHODE CHEN  (toute la plage disponible de TABLE_MINE_PIB_SEL)
#    TX = PIB_MINE / PIB_EN  (% du PIB officiel en dollars 2017)
# ============================================================
# Fenêtre de publication du modèle Chen : 2005-2024. Les années 2000-2004
# (plancher DMSP, valeurs résiduelles non significatives) restent utilisées
# en interne par la rétropolation mais sont exclues des fichiers générés.
df_chen_sel = TABLE_MINE_PIB_SEL[
    TABLE_MINE_PIB_SEL['Mine'].isin(mines_list)
    & (TABLE_MINE_PIB_SEL['Annee'] >= 2005)
][['Annee', 'Mine', 'PIB_MINE', 'PIB_EN']].copy()

df_chen_sel['PIB_MINE'] = pd.to_numeric(df_chen_sel['PIB_MINE'], errors='coerce')
# TX en % du PIB OFFICIEL (PIB_EN), comme les autres modèles — et non
# POURCENTAGE_PIB, qui est la part du total RECONSTRUIT par Chen (les deux
# ne coïncident qu'à l'année d'ancrage 2024).
df_chen_sel['TX_CHEN']  = 100 * df_chen_sel['PIB_MINE'] / df_chen_sel['PIB_EN']
df_chen_sel = df_chen_sel.rename(columns={'PIB_MINE': 'PIB_CHEN'})
df_chen_sel = df_chen_sel[['Annee', 'Mine', 'PIB_CHEN', 'TX_CHEN']]

# ============================================================
# 4. METHODE SCORE PONDERE -- MEILLEURS POIDS (RMSE minimal)
#    best_rmse deja calcule dans la GRILLE DE POIDS (section precedente)
#    TABLEAU_MINE_SCORE contient 6 entites (5 mines + nunavut_reste)
#    pour que la normalisation du score soit correcte (somme = 1 par annee)
# ============================================================
_sb = TABLEAU_MINE_SCORE.copy()
_sb['Score_raw'] = (best_rmse['w_prod']  * _sb['Share_Prod']  +
                    best_rmse['w_viirs'] * _sb['Share_VIIRS'] +
                    best_rmse['w_empl']  * _sb['Share_Empl'])
_sb['Score']     = (_sb['Score_raw']
                    / _sb.groupby('Annee')['Score_raw'].transform('sum'))
_sb['PIB_SCORE'] = _sb['Score'] * _sb['PIB_Nunavut']
_sb['TX_SCORE']  = _sb['Score'] * 100   # % du PIB total Nunavut


df_score_sel = (
    _sb[_sb['Mine'].isin(mines_list)]
    [['Annee', 'Mine', 'PIB_SCORE', 'TX_SCORE']]
    .copy()
    .reset_index(drop=True)
)
print(f"  Score* meilleurs poids : w_prod={best_rmse['w_prod']:.1f},"
      f" w_viirs={best_rmse['w_viirs']:.1f},"
      f" w_empl={best_rmse['w_empl']:.1f}"
      f" | RMSE={best_rmse['RMSE']:,.1f} M$")

# ============================================================
# 5. METHODE STATISTIQUE CANADA  (SAMP alloué au prorata des DI + VAOA/VAF)
#    PIB_mine = SAM_mine + VAOA_mine  (or) / SAM_mine + VAF_EN (fer)
#               / SAM_mine seul (Goose : pas de production avant 2025, aucune VAOA)
#    Source   : TABLE_DN_SAM  — plage 2005-2024 (valeurs NaN avant 2005)
# ============================================================
_sc_cols_map = {
    'Mine_Meadowbank': ('PIB_MBK_SC', 'TX_PIB_MBK_SC'),
    'Mine_Meliadine':  ('PIB_MEL_SC', 'TX_PIB_MEL_SC'),
    'Mine_Hope_Bay':   ('PIB_HB_SC',  'TX_PIB_HB_SC'),
    'Mine_Baffinland': ('PIB_BAF_SC', 'TX_PIB_BAF_SC'),
    'Mine_Goose':      ('PIB_BR_SC',  'TX_PIB_BR_SC'),
}
_rows_sc = []
for _mine, (_col_pib, _col_tx) in _sc_cols_map.items():
    for _, _row in TABLE_DN_SAM.reset_index().iterrows():
        _rows_sc.append({
            'Annee':  int(_row['Annee']),
            'Mine':   _mine,
            'PIB_SC': pd.to_numeric(_row.get(_col_pib), errors='coerce'),
            'TX_SC':  pd.to_numeric(_row.get(_col_tx),  errors='coerce'),
        })
df_statcan_long = pd.DataFrame(_rows_sc)

# ============================================================
# 6. METHODE LUMINOSITE (DN)  — allocation VAOA + SAM par parts de
#    luminosité VIIRS par mine (section MODELE DONNEES DE LUMINOSITES)
#    Source : TABLE_DN_VAOA_SAM — fenêtre de publication 2005-2024
# ============================================================
_dn_cols_map = {
    'Mine_Meadowbank': ('PIB_MBK_DN', 'TX_PIB_MBK_DN'),
    'Mine_Meliadine':  ('PIB_MEL_DN', 'TX_PIB_MEL_DN'),
    'Mine_Hope_Bay':   ('PIB_HB_DN',  'TX_PIB_HB_DN'),
    'Mine_Baffinland': ('PIB_BAF_DN', 'TX_PIB_BAF_DN'),
    'Mine_Goose':      ('PIB_BR_DN',  'TX_PIB_BR_DN'),
}
_rows_dn = []
for _mine, (_col_pib, _col_tx) in _dn_cols_map.items():
    for _, _row in TABLE_DN_VAOA_SAM.reset_index().iterrows():
        _rows_dn.append({
            'Annee':  int(_row['Annee']),
            'Mine':   _mine,
            'PIB_DN': pd.to_numeric(_row.get(_col_pib), errors='coerce'),
            'TX_DN':  pd.to_numeric(_row.get(_col_tx),  errors='coerce'),
        })
df_lum_long = pd.DataFrame(_rows_dn)
df_lum_long = df_lum_long[df_lum_long['Annee'] >= 2005].reset_index(drop=True)

# ============================================================
# FUSION COMPLETE (format long, outer join sur toutes les annees)
# NaN = methode non disponible pour cette annee
# ============================================================
TABLE_COMP = (
    TABLE_EMPL_LONG
    .merge(df_log_ols,      on=['Annee', 'Mine'], how='outer')
    .merge(df_chen_sel,     on=['Annee', 'Mine'], how='outer')
    .merge(df_score_sel,    on=['Annee', 'Mine'], how='outer')
    .merge(df_statcan_long, on=['Annee', 'Mine'], how='outer')
    .merge(df_lum_long,     on=['Annee', 'Mine'], how='outer')
)
# Tri : année puis ordre canonique des mines (Goose en dernier), et non l'ordre
# alphabétique du nom interne (qui placerait Goose en 2e position).
_ORD_MINE_COMP = {m: i for i, m in enumerate(
    ['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay', 'Mine_Baffinland', 'Mine_Goose'])}
TABLE_COMP = (
    TABLE_COMP.assign(_o=TABLE_COMP['Mine'].map(_ORD_MINE_COMP).fillna(99))
    .sort_values(['Annee', '_o']).drop(columns='_o').reset_index(drop=True)
)

# Purge des lignes sans AUCUNE valeur de modèle (ex. années 2000-2004,
# hors fenêtre de publication de tous les modèles) : évite des années
# vides dans les pivots, exports Excel/LaTeX et axes des graphiques.
_cols_mod_comp = [c for c in TABLE_COMP.columns if c.startswith(('PIB_', 'TX_'))]
TABLE_COMP = TABLE_COMP.dropna(subset=_cols_mod_comp, how='all').reset_index(drop=True)

TABLE_COMP['Mine_Label'] = TABLE_COMP['Mine'].map(mines_labels).fillna(TABLE_COMP['Mine'])

# Source des sorties Luminosité (tableau par mine et figure) : TABLE_COMP, dont
# PIB_DN et TX_DN sont remplacés par la série publiée 2005-2024 (TABLE_DN_LUM_PUB).
# TABLE_COMP n'est pas modifié : les sections suivantes gardent la fenêtre 2009-2024.
_rows_lum_pub = []
for _mine, (_col_pib, _col_tx) in _dn_cols_map.items():
    for _, _row in TABLE_DN_LUM_PUB.iterrows():
        _rows_lum_pub.append({
            'Annee':  int(_row['Annee']),
            'Mine':   _mine,
            'PIB_DN': pd.to_numeric(_row.get(_col_pib), errors='coerce'),
            'TX_DN':  pd.to_numeric(_row.get(_col_tx),  errors='coerce'),
        })
TABLE_COMP_LUM_PUB = (TABLE_COMP.drop(columns=['PIB_DN', 'TX_DN'])
                      .merge(pd.DataFrame(_rows_lum_pub), on=['Annee', 'Mine'], how='left'))
# Contrôle : de 2009 à 2024, la série publiée est celle du modèle
_chk_pub = (TABLE_COMP[TABLE_COMP['Annee'] >= 2009][['Annee', 'Mine', 'PIB_DN']]
            .merge(TABLE_COMP_LUM_PUB[['Annee', 'Mine', 'PIB_DN']], on=['Annee', 'Mine'],
                   suffixes=('_mod', '_pub')))
assert np.allclose(_chk_pub['PIB_DN_mod'], _chk_pub['PIB_DN_pub'], equal_nan=True), \
    "publication Luminosité : écart avec le modèle sur 2009-2024"

# Même principe pour le modèle de Statistique Canada (série publiée à partir de 2007)
_rows_sc_pub = []
for _mine, (_col_pib, _col_tx) in _sc_cols_map.items():
    for _, _row in TABLE_DN_SC_PUB.iterrows():
        _rows_sc_pub.append({
            'Annee':  int(_row['Annee']),
            'Mine':   _mine,
            'PIB_SC': pd.to_numeric(_row.get(_col_pib), errors='coerce'),
            'TX_SC':  pd.to_numeric(_row.get(_col_tx),  errors='coerce'),
        })
TABLE_COMP_SC_PUB = (TABLE_COMP.drop(columns=['PIB_SC', 'TX_SC'])
                     .merge(pd.DataFrame(_rows_sc_pub), on=['Annee', 'Mine'], how='left'))
_chk_pub_sc = (TABLE_COMP[TABLE_COMP['Annee'] > ANNEE_FIN_PUB_HP_SC][['Annee', 'Mine', 'PIB_SC']]
               .merge(TABLE_COMP_SC_PUB[['Annee', 'Mine', 'PIB_SC']], on=['Annee', 'Mine'],
                      suffixes=('_mod', '_pub')))
assert np.allclose(_chk_pub_sc['PIB_SC_mod'], _chk_pub_sc['PIB_SC_pub'], equal_nan=True), \
    "publication Statistique Canada : écart avec le modèle à partir de 2009"
_SRC_PUB = {'Luminosité': TABLE_COMP_LUM_PUB, 'StatCan': TABLE_COMP_SC_PUB}

# ============================================================
# TABLEAUX PIVOTES : Annee (lignes) x Mine (colonnes)
# Chaque tableau ne montre QUE les annees ou la methode a des donnees
# Colonnes alternees M$ / %  |  une feuille Excel par modele
# ============================================================
modeles_info = {
    'Emploi':  ('PIB_Emploi', 'TX_Emploi'),
    'OLS':     ('PIB_OLS',    'TX_OLS'),
    'Chen':    ('PIB_CHEN',   'TX_CHEN'),
    'Score':   ('PIB_SCORE',  'TX_SCORE'),
    'StatCan': ('PIB_SC',     'TX_SC'),
    # Modèle Luminosité (clé DN^beta appliquée à VAOA + VAF + SAMP) : il est
    # l'un des trois modèles principaux de la synthèse, d'où un tableau par
    # mine au même format que les autres (tableau_pib_mines_Luminosite.tex).
    'Luminosité': ('PIB_DN',  'TX_DN'),
}

def _slug_modele(nom):
    """Nom de fichier/label sans accent ni espace (ex. 'Luminosité' -> 'Luminosite')."""
    return (nom.replace('é', 'e').replace('è', 'e').replace('ê', 'e')
               .replace('à', 'a').replace('ç', 'c').replace(' ', '_'))

mines_order = list(mines_labels.values())
pivots = {}

for modele, (col_pib, col_tx) in modeles_info.items():

    # Annees pour lesquelles ce modele a au moins une valeur non-NaN
    _src_piv   = _SRC_PUB.get(modele, TABLE_COMP)
    df_mod     = _src_piv.dropna(subset=[col_pib])
    annees_mod = sorted(df_mod['Annee'].dropna().unique().astype(int))

    if not annees_mod:
        print(f"  MODELE {modele} : aucune donnee disponible.")
        continue

    df_filtre = _src_piv[_src_piv['Annee'].isin(annees_mod)]

    # Pivot M$
    pib_piv = df_filtre.pivot_table(
        index='Annee', columns='Mine_Label', values=col_pib, aggfunc='mean'
    ).reindex(columns=mines_order)
    pib_piv['Total (M$)'] = pib_piv.sum(axis=1, min_count=1)

    # Pivot %
    tx_piv = df_filtre.pivot_table(
        index='Annee', columns='Mine_Label', values=col_tx, aggfunc='mean'
    ).reindex(columns=mines_order)
    tx_piv['Total (%)'] = tx_piv.sum(axis=1, min_count=1)

    # MultiIndex alternee : (Mine, M$), (Mine, %), ..., (Total, M$), (Total, %)
    df_pib = pib_piv.copy()
    df_pib.columns = pd.MultiIndex.from_tuples(
        [(c, 'M$') for c in mines_order] + [('Total', 'M$')]
    )
    df_tx = tx_piv.copy()
    df_tx.columns = pd.MultiIndex.from_tuples(
        [(c, '%') for c in mines_order] + [('Total', '%')]
    )
    interleaved_cols = []
    for m in mines_order:
        interleaved_cols += [(m, 'M$'), (m, '%')]
    interleaved_cols += [('Total', 'M$'), ('Total', '%')]

    combined = pd.concat([df_pib, df_tx], axis=1)[interleaved_cols]
    combined.index.name = 'Annee'
    pivots[modele] = combined

    # Affichage console
    print("\n" + "="*75)
    print(f"  MODELE : {modele}  |  {min(annees_mod)}-{max(annees_mod)}"
          f"  ({len(annees_mod)} annees)  |  M$ CAD 2017")
    print("="*75)
    print(pib_piv.to_string(float_format=lambda x: f"{x:>10,.1f}"))
    print(f"\n  Pourcentages du PIB Nunavut (%):")
    print(tx_piv.to_string(float_format=lambda x: f"{x:>8.1f}"))

# ============================================================
# EXPORT EXCEL -- une feuille par modele + feuille Donnees_Long complete
# ============================================================
output_path = os.path.join(tab_dir, "tableau_pib_mines_pivot.xlsx")

with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
    for modele, pivot_df in pivots.items():
        pivot_df.to_excel(writer, sheet_name=modele)

    TABLE_COMP_OUT = (TABLE_COMP
                      .drop(columns='Mine')
                      .rename(columns={'Mine_Label': 'Mine'}))
    TABLE_COMP_OUT.to_excel(writer, sheet_name='Donnees_Long', index=False)

print(f"\nTableaux pivotes exportes : {output_path}")

# ============================================================
# EXPORT LATEX AMELIORE -- un fichier .tex par modele + Donnees_Long
# ============================================================
latex_dir = tab_dir
os.makedirs(latex_dir, exist_ok=True)

# Années à effectifs incomplets : citées par la note du tableau Emploi ci-dessous,
# puis exclues de la référence emploi dans la section du biais de la clé lumineuse
ANNEES_EMPLOI_INCOMPLET = {2012}   # effectifs codés 0 pour Meliadine, Hope Bay, Baffinland, Goose → référence emploi dégénérée

for modele, pivot_df in pivots.items():
    _mod_slug   = _slug_modele(modele)
    output_path = os.path.join(latex_dir, f"tableau_pib_mines_{_mod_slug}.tex")

    _mines_cols = [m for m in mines_order if (m, 'M$') in pivot_df.columns]
    n_groupes   = len(_mines_cols) + 1  # mines + Total
    col_fmt     = 'l' + ('rr' * n_groupes)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"  \centering" + "\n")
        f.write(r"  \footnotesize" + "\n")
        f.write(r"  \setlength{\tabcolsep}{4pt}" + "\n")
        # Nom du modèle tel que l'écrit le mémoire, et fenêtre publiée (calculée)
        _nom_cap = {'StatCan': 'Statistique Canada', 'OLS': 'MCO',
                    'Score': 'de score pondéré', 'Chen': 'de Chen'}.get(modele, modele)
        f.write(f"  \\caption{{PIB des mines du Nunavut --- modèle {_nom_cap} "
                f"(M\\$ CAD 2017), {int(min(pivot_df.index))}--{int(max(pivot_df.index))}}}\n")
        f.write(r"  \label{tab:pib_mines_" + _mod_slug.lower() + "}\n")
        f.write(r"  \begin{tabular}{" + col_fmt + "}\n")
        f.write(r"    \hline\hline" + "\n")

        # En-tête niveau 1 : noms de mines + Total
        _h1 = [r"\multirow{2}{*}{Année}"]
        for m in _mines_cols:
            _h1.append(r"\multicolumn{2}{c}{" + m + "}")
        _h1.append(r"\multicolumn{2}{c}{Total}")
        f.write("    " + " & ".join(_h1) + r" \\" + "\n")

        # cmidrule pour chaque paire (M$ | %)
        _cmid = []
        for i in range(n_groupes):
            c1 = 2 + 2 * i
            c2 = c1 + 1
            _cmid.append(r"\cmidrule(lr){" + f"{c1}-{c2}" + "}")
        f.write("    " + "".join(_cmid) + "\n")

        # En-tête niveau 2 : M$ / %
        _h2 = [""]
        for _ in range(n_groupes):
            _h2.append(r"M\$")
            _h2.append(r"\%")
        f.write("    " + " & ".join(_h2) + r" \\" + "\n")
        f.write(r"    \hline" + "\n")

        # Lignes de données
        for annee in pivot_df.index:
            cells = [str(int(annee))]
            for m in _mines_cols + ['Total']:
                val_m = pivot_df.loc[annee, (m, 'M$')] if (m, 'M$') in pivot_df.columns else np.nan
                val_p = pivot_df.loc[annee, (m, '%')]  if (m, '%')  in pivot_df.columns else np.nan
                cells.append(_fmt_fr(val_m, 1))
                cells.append(_fmt_fr(val_p, 1))
            f.write("    " + " & ".join(cells) + r" \\" + "\n")

        f.write(r"    \hline\hline" + "\n")
        f.write(r"  \end{tabular}" + "\n")
        f.write(r"  \begin{minipage}{\linewidth}" + "\n")
        _note_sc = ""
        # Valeurs nulles (Emploi, Luminosité, Chen) : phrase écrite seulement si
        # le tableau contient au moins une valeur nulle
        _a_zero = bool((pivot_df[[(m, 'M$') for m in _mines_cols]] == 0).any().any())
        if modele == 'OLS':
            # Règle d'estimation : DN nulle remplacée par 1 avant le logarithme
            # (compute_log_and_diff_lum)
            _note_sc = ("Une luminosité nulle est traitée comme $\\mathrm{DN} = 1$ "
                        "(section~\\ref{subsec:res_ols}). ")
        if modele == 'Emploi' and _a_zero:
            # Années à effectifs incomplets : mines dont les effectifs sont
            # déclarés, relevées sur TABLE_EMPLOI (non écrites en dur)
            _inc = []
            for _an_inc in sorted(a for a in ANNEES_EMPLOI_INCOMPLET if a in pivot_df.index):
                _r_emp = TABLE_EMPLOI[TABLE_EMPLOI['Annee'] == _an_inc]
                _decl = [mines_labels[_m] for _m in mines_labels
                         if _m in _r_emp.columns and (_r_emp[_m].fillna(0) > 0).any()]
                if _decl:
                    _inc.append(f"en {_an_inc}, seuls les effectifs de "
                                + (", ".join(_decl[:-1]) + " et " + _decl[-1] if len(_decl) > 1 else _decl[0])
                                + " sont déclarés")
            _note_sc += ("Une valeur nulle signale que la mine ne déclare ni effectif ni production "
                         "cette année-là (section~\\ref{subsec:modele_emploi})"
                         + "".join(" ; " + _t for _t in _inc) + ". ")
        if modele == 'Luminosité':
            if _a_zero:
                _note_sc += ("Une valeur nulle signale une luminosité nulle du site "
                             "(section~\\ref{subsec:modele_luminosite}). ")
            # Mines hors panel dans la clé (SAMP ou VAOA) les années du tableau
            _hp_ans = {_n: sorted(a for a in set(_d['samp']) | set(_d['vaoa']) if a in pivot_df.index)
                       for _n, _d in _HP_LUM.items()}
            _hp_ans = {_n: _l for _n, _l in _hp_ans.items() if _l}
            if _hp_ans:
                _hp_n = list(_hp_ans)
                _note_sc += (_en_annees(sorted(set().union(*_hp_ans.values())))
                             + ", le total exclut la part, non reportée, "
                             + ("des mines hors panel " + ", ".join(_hp_n[:-1]) + " et " + _hp_n[-1]
                                if len(_hp_n) > 1 else "de la mine hors panel " + _hp_n[0])
                             + " (tableau~\\ref{tab:lum_hors_panel}). ")
            _vaoa_na = _PUB_LUM_VAOA_NA[_PUB_LUM_VAOA_NA['Annee'].isin(pivot_df.index)]
            for _, _r in _vaoa_na.iterrows():
                _note_sc += ("La valeur ajoutée aurifère de " + str(int(_r['Annee'])) + " ("
                             + _fmt_fr(_r['VAOA_EN'], 1) + r"~M\$), sans mine d'or productrice, "
                             "n'est pas allouée. ")
        if modele == 'Chen' and _a_zero:
            # Valeurs nulles : règle d'affichage du modèle (DN absente ou <= SEUIL_DN_CHEN)
            _note_sc = ("Une valeur nulle signale une luminosité du site absente ou inférieure ou "
                        "égale au seuil de détection ($\\mathrm{DN} \\le "
                        + _fmt_fr(SEUIL_DN_CHEN, 0 if float(SEUIL_DN_CHEN).is_integer() else 1)
                        + "$ ; éq.~\\eqref{eq:chen_seuil}). ")
        if modele == 'StatCan':
            _txt_sc_manq_tab = _txt_di_non_decl(pivot_df.index)
            _ans_jer_tab = [a for a in _ANS_JER_SC if a in pivot_df.index]
            if _txt_sc_manq_tab:
                _note_sc = ("Une valeur nulle signale des dépenses d'investissement non déclarées "
                            "cette année-là, d'où une part nulle du SAMP "
                            "(section~\\ref{subsec:allocation_samp}). ")
            if _ans_jer_tab:
                _note_sc += (_en_annees(_ans_jer_tab) + ", la mine de diamants "
                             "Jericho, extérieure au panel, entre dans la clé avec ses DI "
                             "déclarées ; sa part n'est pas reportée, et le total des cinq "
                             "mines est inférieur d'autant à l'agrégat officiel, qu'il "
                             "reproduit les autres années. ")
        f.write((r"    \setstretch{1}\vspace{2pt}\footnotesize \textit{Note :} "
                 r"\% : part du PIB territorial du Nunavut. "
                 + _note_sc).rstrip() + "\n")
        f.write(r"  \end{minipage}" + "\n")
        f.write(r"\end{table}" + "\n")

    print(f"  Tableau LaTeX exporté : {output_path}")

    # Export Excel individuel par modèle
    _xl_mod_path = os.path.join(tab_dir, f"tableau_pib_mines_{_mod_slug}.xlsx")
    with pd.ExcelWriter(_xl_mod_path, engine='openpyxl') as _writer:
        # Feuille M$ — pivot Annee × Mine
        _pib_xl = pivot_df[[c for c in pivot_df.columns if c[1] == 'M$']].copy()
        _pib_xl.columns = [m for m, _ in _pib_xl.columns]
        _pib_xl.reset_index(inplace=True)
        _pib_xl.to_excel(_writer, sheet_name='Valeurs_M$', index=False)

        # Feuille % — pivot Annee × Mine
        _tx_xl = pivot_df[[c for c in pivot_df.columns if c[1] == '%']].copy()
        _tx_xl.columns = [m for m, _ in _tx_xl.columns]
        _tx_xl.reset_index(inplace=True)
        _tx_xl.to_excel(_writer, sheet_name='Part_PIB_pct', index=False)

        # Feuille combinée (M$ et % interleaved)
        _comb_xl = pivot_df.copy()
        _comb_xl.columns = [f"{m} ({u})" for m, u in _comb_xl.columns]
        _comb_xl.reset_index(inplace=True)
        _comb_xl.to_excel(_writer, sheet_name='Combine', index=False)
    print(f"  Tableau Excel exporté  : {_xl_mod_path}")

# Export du tableau long avec améliorations LaTeX
output_path_long = os.path.join(latex_dir, "tableau_pib_mines_donnees_long.tex")

TABLE_COMP_OUT = (
    TABLE_COMP
    .drop(columns='Mine')
    .rename(columns={'Mine_Label': 'Mine'})
)

# Formatage des nombres pour le tableau long (français : virgule + espace fine)
df_long_latex = TABLE_COMP_OUT.copy()
cols_pib = ['PIB_Emploi', 'PIB_OLS', 'PIB_CHEN', 'PIB_SCORE', 'PIB_SC', 'PIB_DN']
cols_tx  = ['TX_Emploi',  'TX_OLS',  'TX_CHEN',  'TX_SCORE',  'TX_SC',  'TX_DN']

for col in cols_pib:
    if col in df_long_latex.columns:
        df_long_latex[col] = df_long_latex[col].apply(lambda x: _fmt_fr(x, 1))

for col in cols_tx:
    if col in df_long_latex.columns:
        df_long_latex[col] = df_long_latex[col].apply(lambda x: _fmt_fr(x, 1))

# Renommer les colonnes pour un affichage propre en LaTeX (échappe $ et %)
_rename_long = {
    'PIB_Emploi': r'Emploi (M\$)', 'TX_Emploi': r'Emploi (\%)',
    'PIB_OLS':    r'OLS (M\$)',    'TX_OLS':    r'OLS (\%)',
    'PIB_CHEN':   r'Chen (M\$)',   'TX_CHEN':   r'Chen (\%)',
    'PIB_SCORE':  r'Score (M\$)',  'TX_SCORE':  r'Score (\%)',
    'PIB_SC':     r'StatCan (M\$)','TX_SC':     r'StatCan (\%)',
    'PIB_DN':     r'Luminosité (M\$)', 'TX_DN': r'Luminosité (\%)',   # underscores échappés
}
df_long_latex = df_long_latex.rename(columns=_rename_long)

# Export du tableau long avec en-tête LaTeX
with open(output_path_long, 'w', encoding='utf-8') as f:
    f.write("\\begin{table}[htbp]\n")
    f.write("\\centering\n")
    f.write("\\caption{Données longues du PIB des mines du Nunavut --- "
            "Toutes méthodes (M\\$ CAD 2017 et \\% du PIB territorial)}\n")
    f.write("\\label{tab:pib_mines_long}\n")
    f.write("\\scriptsize\n")  # Police plus petite pour le tableau long

    latex_str = df_long_latex.to_latex(
        index=False,
        escape=False,
        # index=False : autant de spécifications que de colonnes publiées.
        column_format='l' + 'r' * (len(df_long_latex.columns) - 1)
    )

    latex_str = latex_str.replace('\\toprule',    '\\hline\\hline')
    latex_str = latex_str.replace('\\midrule',    '\\hline')
    latex_str = latex_str.replace('\\bottomrule', '\\hline\\hline')

    f.write(latex_str)
    f.write("\\end{table}\n")

print("\nExport LaTeX amélioré terminé.")

# ============================================================
# FONCTION D'EXPORT POUR TABLEAUX COMPARATIFS MULTI-MÉTHODES
# ============================================================
def export_tableau_comparatif_latex(pivots, output_path):
    """
    Exporte un tableau comparatif de toutes les méthodes pour une année sélectionnée.
    Format : Mine et Total sur 1 colonne, valeur 'M$ (%)' formatée en français.
    """
    n_cols = len(mines_order) + 2  # Année + N mines + Total
    col_fmt = 'l' + 'r' * (n_cols - 1)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"  \centering" + "\n")
        f.write(r"  \footnotesize" + "\n")
        f.write(r"  \setlength{\tabcolsep}{4pt}" + "\n")
        f.write(r"  \caption{Comparaison des méthodes d'estimation du PIB minier "
                r"(M\$ CAD 2017, part en \% du PIB territorial)}" + "\n")
        f.write(r"  \label{tab:pib_comparatif_methodes}" + "\n")
        f.write(r"  \begin{tabular}{" + col_fmt + "}" + "\n")
        f.write(r"    \hline\hline" + "\n")

        # En-tête
        _hdr = ["Année"] + list(mines_order) + ["Total"]
        f.write("    " + " & ".join(_hdr) + r" \\" + "\n")
        f.write(r"    \hline" + "\n")

        # Données pour chaque méthode
        for methode in pivots.keys():
            df = pivots[methode]
            f.write(r"    \multicolumn{" + str(n_cols) + r"}{l}{\textbf{Méthode "
                    + methode + r"}} \\" + "\n")

            for annee in df.index:
                cells = [str(int(annee))]
                for mine in list(mines_order) + ['Total']:
                    val_m = df.loc[annee, (mine, 'M$')] if (mine, 'M$') in df.columns else np.nan
                    val_p = df.loc[annee, (mine, '%')]  if (mine, '%')  in df.columns else np.nan
                    if pd.notna(val_m) and pd.notna(val_p):
                        cells.append(f"{_fmt_fr(val_m, 1)} ({_fmt_fr(val_p, 1)}\\%)")
                    else:
                        cells.append("---")
                f.write("    " + " & ".join(cells) + r" \\" + "\n")
            f.write(r"    \hline" + "\n")

        f.write(r"    \hline" + "\n")
        f.write(r"  \end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")

# Export du tableau comparatif
output_path_comp = os.path.join(latex_dir, "tableau_pib_comparatif_methodes.tex")
export_tableau_comparatif_latex(pivots, output_path_comp)
print(f"Tableau comparatif des méthodes exporté : {output_path_comp}")

# ══════════════════════════════════════════════════════════════════════════════
# EXPORT EXCEL — PIB PAR MINE (toutes méthodes + données longues)
# ══════════════════════════════════════════════════════════════════════════════
_xl_pib_path = os.path.join(tab_dir, "tableau_pib_mines_all_modeles.xlsx")
with pd.ExcelWriter(_xl_pib_path, engine='openpyxl') as _writer:
    # Une feuille par modèle (pivot Annee × Mine, M$ et %)
    for _modele, _pivot_df in pivots.items():
        # Aplatir le MultiIndex de colonnes pour Excel
        _df_xl = _pivot_df.copy()
        _df_xl.columns = [f"{m} ({u})" for m, u in _df_xl.columns]
        _df_xl.reset_index(inplace=True)
        _sheet = _modele[:31]  # Excel limite les noms de feuilles à 31 caractères
        _df_xl.to_excel(_writer, sheet_name=_sheet, index=False)

    # Feuille données longues (toutes méthodes, format long)
    TABLE_COMP_OUT.to_excel(_writer, sheet_name='Donnees_longues', index=False)

    # Feuille résumé comparatif (moyenne M$ par mine × méthode)
    _rows_comp = []
    for _modele, _pivot_df in pivots.items():
        for _mine in mines_order:
            if (_mine, 'M$') in _pivot_df.columns:
                _avg = _pivot_df[(_mine, 'M$')].mean(skipna=True)
                _tx  = _pivot_df[(_mine, '%')].mean(skipna=True) if (_mine, '%') in _pivot_df.columns else np.nan
                _rows_comp.append({'Modèle': _modele, 'Mine': _mine,
                                   'PIB moy. (M$)': round(_avg, 2),
                                   'Part moy. (%)': round(_tx, 2)})
    pd.DataFrame(_rows_comp).to_excel(_writer, sheet_name='Resume_comparatif', index=False)

print(f"  ✔ Excel PIB par mine sauvegardé : {_xl_pib_path}")

#%% GRAPHIQUES PIB PRÉDIT PAR MINE — UN GRAPHIQUE PAR MODÈLE
################################################################################
# GRAPHIQUES PIB PRÉDIT PAR MINE — UN GRAPHIQUE PAR MODÈLE  (style mémoire)
# Structure : 1 figure par modèle  ×  5 sous-graphiques (3×2, 6e axe masqué), un par mine
# Chaque sous-graphique : diagramme en barres  Année → PIB prédit (M$ CAD 2017)
################################################################################

# ── Style académique global ───────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        12,
    'axes.titlesize':   13,
    'axes.labelsize':   12,
    'xtick.labelsize':  11,
    'ytick.labelsize':  11,
    'axes.linewidth':   0.8,
    'axes.edgecolor':   '#333333',
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'grid.color':       '#CCCCCC',
    'grid.linewidth':   0.6,
})

# ── Palette sobre (gris neutre + teinte distinctive par mine) ─────────────────
_COULEURS_MINE = {
    'Meadowbank': '#2C5F8A',   # bleu acier
    'Meliadine':  '#8A4A2C',   # brun rouille
    'Hope Bay':   '#2C7A4B',   # vert sauge
    'Baffinland': '#5C3D8A',   # indigo
    'Goose':      '#B8860B',   # or foncé (Back River)
}

# ── Titres concis style article scientifique ──────────────────────────────────
_TITRES_MODELE = {
    'Emploi': (
        "Contribution au PIB estimée par la méthode de l'emploi",
        "Part de l'emploi minier rapportée au PIB réel du Nunavut (dollars de 2017)"
    ),
    'OLS': (
        "Contribution au PIB estimée par la méthode OLS log-log",
        "Régression Log(PIB) ~ Log(luminosité VIIRS) — erreurs robustes HC3 (dollars de 2017)"
    ),
    'Chen': (
        "Contribution au PIB estimée par la méthode de Chen et al. (2011)",
        "Taux de croissance pondéré : luminosité VIIRS × croissance du PIB du Nunavut (dollars de 2017)"
    ),
    'Score': (
        "Contribution au PIB estimée par la méthode du score pondéré",
        f"Poids optimaux (RMSE minimal) : w_prod = {best_rmse['w_prod']:.1f}, "
        f"w_viirs = {best_rmse['w_viirs']:.1f}, "
        f"w_empl = {best_rmse['w_empl']:.1f} (dollars de 2017)"
    ),
    'Luminosité': (
        "Contribution au PIB estimée par la méthode des données de luminosité",
        "Allocation de la VAOA et du SAM selon les parts de luminosité VIIRS par mine (dollars de 2017)"
    ),
}

# ── Noms officiels pour les sous-titres de sous-graphiques ───────────────────
_NOMS_MINE = {
    'Meadowbank': 'Mine Meadowbank (or, Agnico Eagle)',
    'Meliadine':  'Mine Meliadine (or, Agnico Eagle)',
    'Hope Bay':   'Mine Hope Bay (or, TMAC Resources)',
    'Baffinland': 'Mine Mary River — Baffinland (fer)',
    'Goose':      'Mine Goose — Back River (or, B2Gold)',
}
# ── Modèles à tracer : les mêmes que les tableaux (le modèle Luminosité est
#    désormais inclus dans modeles_info) ───────────────────────────────────────
_MODELES_INFO_FIG = dict(modeles_info)
_MODELES_INFO_FIG.setdefault('Luminosité', ('PIB_DN', 'TX_DN'))

# ── Boucle principale : un graphique par modèle ───────────────────────────────
for modele, (col_pib, _col_tx) in _MODELES_INFO_FIG.items():

    _src_fig = _SRC_PUB.get(modele, TABLE_COMP)
    df_m = (
        _src_fig[_src_fig['Mine_Label'].isin(mines_order)]
        .dropna(subset=[col_pib])
        [['Annee', 'Mine_Label', col_pib]]
        .copy()
    )

    if df_m.empty:
        print(f"  [{modele}] Aucune donnée — graphique ignoré.")
        continue

    titre_principal, sous_titre = _TITRES_MODELE.get(
        modele, (modele, ""))

    fig, axes = plt.subplots(3, 2, figsize=(14, 13))

    # Titre principal + sous-titre
#    fig.text(0.5, 0.995, titre_principal,
#             ha='center', va='top',
#             fontsize=13, fontweight='bold', fontstyle='normal',        # ↑ 12 → 13
#             fontfamily='serif')
#    fig.text(0.5, 0.965, sous_titre,
#             ha='center', va='top',
#             fontsize=9, fontstyle='italic', color='#444444',           # ↑ 8.5 → 9
#             fontfamily='serif')

    # Calcul de l'échelle Y commune (optionnel : facilite la comparaison inter-mines)
    y_max_global = df_m[col_pib].max() if not df_m.empty else 1

    for ax, mine_label in zip(axes.flatten(), mines_order):

        df_mine = (df_m[df_m['Mine_Label'] == mine_label]
                   .sort_values('Annee')
                   .copy())

        nom_complet = _NOMS_MINE.get(mine_label, mine_label)
        color       = _COULEURS_MINE.get(mine_label, '#555555')

        if df_mine.empty:
            ax.set_title(nom_complet, fontsize=11, fontweight='bold',    # ↑ 10 → 11
                         pad=6, color=color)
            ax.text(0.5, 0.5, 'Données non disponibles pour ce modèle',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=10, color='#888888', fontstyle='italic')    # ↑ 9 → 10
            ax.set_axis_off()
            continue

        x_ann  = df_mine['Annee'].astype(int).values
        y_vals = df_mine[col_pib].values

        # ── Barres ────────────────────────────────────────────────────────────
        ax.bar(
            x_ann, y_vals,
            color=color,
            alpha=0.75,
            edgecolor='white',
            linewidth=0.4,
            width=0.75,
            zorder=2
        )

        # ── Axes ──────────────────────────────────────────────────────────────
        ax.set_title(nom_complet, fontsize=11, fontweight='bold',        # ↑ 10 → 11
                     pad=6, color=color)
        ax.set_xlabel('Année', fontsize=10, labelpad=4)                  # ↑ 9 → 10
        ax.set_ylabel('PIB estimé (M$ CAD, base 2017)', fontsize=10, labelpad=4)  # ↑ 9 → 10

        # Ticks en X : afficher toutes les années disponibles
        ax.set_xticks(x_ann)
        ax.set_xticklabels(
            [str(a) for a in x_ann],
            rotation=55, ha='right', fontsize=9                          # ↑ 8 → 9
        )

        # Ticks en Y : formatés avec séparateur de milliers
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: _fr(v))
        )
        ax.set_ylim(bottom=0, top=y_max_global * 1.08)

        # ── Grille horizontale uniquement ─────────────────────────────────────
        ax.yaxis.grid(True, linestyle=':', linewidth=0.6,
                      color='#AAAAAA', zorder=0)
        ax.set_axisbelow(True)

        # ── Spines : garder seulement bas + gauche ────────────────────────────
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(0.7)
        ax.spines['bottom'].set_linewidth(0.7)

        # ── Ligne de base à y = 0 ─────────────────────────────────────────────
        ax.axhline(0, color='#333333', linewidth=0.7, zorder=1)

    # ── Grille 3×2 pour 5 mines : masquer le(s) axe(s) inutilisé(s) (6e) ─────
    for _ax_vide in axes.flatten()[len(mines_order):]:
        _ax_vide.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.955])

    # ── Sauvegarde haute résolution (300 dpi pour impression) ─────────────────
    _modele_safe = modele.replace('é', 'e').replace(' ', '_')
    fig_path = os.path.join(fig_dir, f"PIB_mine_{_modele_safe}.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"  ✔ [{modele}] Figure sauvegardée : {fig_path}")

# ── Réinitialiser les paramètres matplotlib par défaut après les figures ──────
plt.rcdefaults()

print("\n  ✔ Tous les graphiques PIB par mine ont été générés (style mémoire).")

#%% GRAPHIQUES PIB PRÉDIT — UN GRAPHIQUE PAR MINE, TOUS LES MODÈLES
################################################################################
# GRAPHIQUES PIB PRÉDIT — UN GRAPHIQUE PAR MINE, TOUS LES MODÈLES  (style mémoire)
# Structure : 1 figure par mine (5 figures)
# Chaque figure : diagramme en barres groupées
#   – Axe X   : années (toutes les années disponibles pour la mine)
#   – Groupes  : 1 groupe par année, 1 barre par modèle
#   – Couleur  : une couleur distincte par modèle
#   – Axe Y    : PIB estimé en M$ CAD dollars de 2017
################################################################################

# ── Style académique global ───────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        10,
    'axes.titlesize':   13,                    # ↑ 12 → 13
    'axes.labelsize':   12,                    # ↑ 10 → 12
    'xtick.labelsize':  10,                    # ↑ 8.5 → 10
    'ytick.labelsize':  11,                    # ↑ 9 → 11
    'axes.linewidth':   0.8,
    'axes.edgecolor':   '#333333',
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'grid.color':       '#CCCCCC',
    'grid.linewidth':   0.6,
})

# ── Modèles : libellé → colonne PIB dans TABLE_COMP ──────────────────────────
_MODELES_G = {
    'Emploi':     'PIB_Emploi',
    'OLS':        'PIB_OLS',
    'Chen':       'PIB_CHEN',
    'Score':      'PIB_SCORE',
    'StatCan':    'PIB_SC',
    'Luminosité': 'PIB_DN',
}

# ── Palette de couleurs par modèle ────────────────────────────────────────────
_COULEURS_MODELE = {
    'Emploi':     '#2C5F8A',   # bleu acier
    'OLS':        '#C0392B',   # rouge
    'Chen':       '#7D3C98',   # violet
    'Score':      '#D68910',   # ocre doré
    'StatCan':    '#17A589',   # turquoise
    'Luminosité': '#B03A6B',   # framboise
}

# ── Motifs de hachures pour accessibilité en N&B ─────────────────────────────
_HACHURES_MODELE = {
    'Emploi':     '',
    'OLS':        '///',
    'Chen':       '...',
    'Score':      'xxx',
    'StatCan':    '---',
    'Luminosité': '|||',
}

# ── Noms complets pour les titres ─────────────────────────────────────────────
_NOMS_MINE_COMPLET = {
    'Meadowbank': 'Mine Meadowbank (or, Agnico Eagle)',
    'Meliadine':  'Mine Meliadine (or, Agnico Eagle)',
    'Hope Bay':   'Mine Hope Bay (or, TMAC Resources)',
    'Baffinland': 'Mine Mary River — Baffinland (fer)',
    'Goose':      'Mine Goose — Back River (or, B2Gold)',
}

# ── Plages temporelles officielles d'activité par mine ───────────────────────
_ANNEE_OUVERTURE = {
    'Meadowbank': 2010,
    'Meliadine':  2019,
    'Hope Bay':   2017,
    'Baffinland': 2014,
    'Goose':      2025,   # première production ; construction 2021-2024
}

n_modeles = len(_MODELES_G)
bar_width  = 0.13                          # largeur d'une barre (n_modeles ≤ 7 : n × 0.13 < 1)
offsets    = (np.arange(n_modeles) - (n_modeles - 1) / 2) * bar_width

# ── Boucle principale : un graphique par mine ─────────────────────────────────
for mine_label in mines_order:

    nom_complet  = _NOMS_MINE_COMPLET.get(mine_label, mine_label)
    annee_ouv    = _ANNEE_OUVERTURE.get(mine_label, 0)

    # Filtrer les données pour cette mine — garder les lignes avec ≥1 modèle disponible
    cols_pib_all = list(_MODELES_G.values())
    df_mine = (
        TABLE_COMP[TABLE_COMP['Mine_Label'] == mine_label]
        .copy()
        .dropna(subset=cols_pib_all, how='all')
        .sort_values('Annee')
        .reset_index(drop=True)
    )

    if df_mine.empty:
        print(f"  [{mine_label}] Aucune donnée — graphique ignoré.")
        continue

    annees_dispo = sorted(a for a in df_mine['Annee'].astype(int).unique() if a >= 2005)
    n_annees     = len(annees_dispo)
    x_pos        = np.arange(n_annees)

    # Largeur de figure adaptée au nombre d'années
    fig_width  = max(14, n_annees * 1.1)
    fig_height = 6.5

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # ── Barres groupées : une barre par modèle, groupées par année ────────────
    handles_legende = []
    for i, (modele, col_pib) in enumerate(_MODELES_G.items()):

        y_vals = np.full(n_annees, np.nan)
        for j, annee in enumerate(annees_dispo):
            row = df_mine[df_mine['Annee'] == annee]
            if not row.empty:
                val = pd.to_numeric(row[col_pib].values[0], errors='coerce')
                if pd.notna(val) and val > 0:
                    y_vals[j] = val

        bars = ax.bar(
            x_pos + offsets[i],
            y_vals,
            width=bar_width,
            label=modele,
            color=_COULEURS_MODELE[modele],
            hatch=_HACHURES_MODELE[modele],
            alpha=0.82,
            edgecolor='white',
            linewidth=0.3,
            zorder=2
        )
        # Patch pour la légende (avec hachure visible)
        handles_legende.append(
            mpatches.Patch(
                facecolor=_COULEURS_MODELE[modele],
                hatch=_HACHURES_MODELE[modele],
                edgecolor='#444444',
                linewidth=0.5,
                alpha=0.85,
                label=modele
            )
        )

    # ── Ligne verticale à l'année d'ouverture ─────────────────────────────────
    if annee_ouv in annees_dispo:
        x_ouv = annees_dispo.index(annee_ouv)
        ax.axvline(
            x_ouv - 0.5,
            color='#333333', linewidth=1.1,
            linestyle='--', zorder=3
        )
        ax.text(
            x_ouv - 0.45, ax.get_ylim()[1] * 0.97,
            f'Ouverture ({annee_ouv})',
            fontsize=8, color='#333333',                      # ↑ 7.5 → 8
            fontstyle='italic', va='top'
        )

    # ── Titres et axes ────────────────────────────────────────────────────────
    ax.set_title(
        nom_complet,
        fontsize=13, fontweight='bold', pad=10,               # ↑ 12 → 13
        fontfamily='serif'
    )
    ax.set_xlabel('Année', fontsize=12, labelpad=5)           # ↑ 10 → 12
    ax.set_ylabel('PIB estimé (M$ CAD, base 2017)', fontsize=12, labelpad=5)  # ↑ 10 → 12

    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [str(a) for a in annees_dispo],
        rotation=50, ha='right', fontsize=10                  # ↑ 8.5 → 10
    )

    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: _fr(v))
    )
    ax.set_ylim(bottom=0)
    # Recalculer le max après le tracé (NaN ignorés)
    y_max = df_mine[cols_pib_all].max().max()
    if pd.notna(y_max) and y_max > 0:
        ax.set_ylim(top=y_max * 1.15)

    # ── Grille horizontale légère ─────────────────────────────────────────────
    ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#BBBBBB', zorder=0)
    ax.set_axisbelow(True)

    # ── Spines : bas + gauche uniquement ──────────────────────────────────────
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.7)
    ax.spines['bottom'].set_linewidth(0.7)

    # ── Légende ───────────────────────────────────────────────────────────────
    ax.legend(
        handles=handles_legende,
        title='Modèle d’estimation',
        title_fontsize=10,                                    # ↑ 9 → 10
        fontsize=10,                                          # ↑ 9 → 10
        loc='upper left',
        framealpha=0.92,
        edgecolor='#CCCCCC',
        borderpad=0.7,
        labelspacing=0.4
    )

    # ── Note de bas de figure ─────────────────────────────────────────────────
    fig.text(
        0.5, -0.01,
        ("Note : Les barres absentes signifient que le modèle ne dispose pas "
         "de données pour cette année. "
         "PIB exprimé en millions de dollars canadiens, base 2017."),
        ha='center', fontsize=8, fontstyle='italic', color='#555555',  # ↑ 7.5 → 8
        fontfamily='serif'
    )

    plt.tight_layout(rect=[0, 0.02, 1, 1])

    # ── Sauvegarde haute résolution (300 dpi) ─────────────────────────────────
    safe_name = mine_label.replace(' ', '_').replace('—', '-')
    fig_path  = os.path.join(fig_dir, f"PIB_modeles_{safe_name}.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"  ✔ [{mine_label}] Figure sauvegardée : {fig_path}")

# ── Réinitialiser les paramètres matplotlib par défaut ────────────────────────
plt.rcdefaults()

print("\n  ✔ Tous les graphiques comparatifs (1 figure/mine, tous modèles) ont été générés.")
#%% GRAPHIQUE : Luminosité nocturne du Nunavut
################################################################################
# GRAPHIQUE : Luminosité nocturne du Nunavut
#   — DMSP_SUM          (2000–2013, axe droit)
#   — VIIRS_SUM_RESAMPL (2012–2024, axe gauche)
#   Double axe Y pour respecter les unités hétérogènes des deux capteurs
################################################################################

plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        12,
    'axes.titlesize':   13,
    'axes.labelsize':   12,
    'xtick.labelsize':  11,
    'ytick.labelsize':  11,
    'axes.linewidth':   0.8,
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'grid.color':       '#CCCCCC',
    'grid.linewidth':   0.6,
})

_COL_VIIRS = '#2C5F8A'   # bleu acier
_COL_DMSP  = '#C0392B'   # rouge brique

# ── Préparer les séries ───────────────────────────────────────────────────────
_viirs = (
    VIIRS_NUNAVUT_RESAMPL[['Annee', 'VIIRS_SUM_RESAMPL']]
    .dropna(subset=['VIIRS_SUM_RESAMPL'])
    .sort_values('Annee')
    .reset_index(drop=True)
)
_dmsp = (
    DMSP_NUNAVUT[['Annee', 'DMSP_SUM']]
    .dropna(subset=['DMSP_SUM'])
    .sort_values('Annee')
    .reset_index(drop=True)
)

# ── Figure & double axe ───────────────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(13, 5.5))
ax2 = ax1.twinx()

# DMSP (axe gauche) — ligne tiretée + marqueurs carrés
l_dmsp, = ax1.plot(
    _dmsp['Annee'], _dmsp['DMSP_SUM'],
    color=_COL_DMSP, linewidth=2.0,
    marker='s', markersize=5.5, markeredgecolor='white', markeredgewidth=0.6,
    linestyle='--', zorder=4,
    label='DMSP (2000–2013)'
)
ax1.fill_between(
    _dmsp['Annee'], _dmsp['DMSP_SUM'],
    alpha=0.10, color=_COL_DMSP, zorder=2
)

# VIIRS (axe droit) — ligne pleine + marqueurs ronds
l_viirs, = ax2.plot(
    _viirs['Annee'], _viirs['VIIRS_SUM_RESAMPL'],
    color=_COL_VIIRS, linewidth=2.0,
    marker='o', markersize=5.5, markeredgecolor='white', markeredgewidth=0.6,
    linestyle='-', zorder=4,
    label=r'VIIRS rééchantillonné (2012–2024)'
)
ax2.fill_between(
    _viirs['Annee'], _viirs['VIIRS_SUM_RESAMPL'],
    alpha=0.10, color=_COL_VIIRS, zorder=2
)

# ── Zone de chevauchement DMSP/VIIRS (2012–2013) ─────────────────────────────
ax1.axvspan(2011.55, 2013.45, alpha=0.06, color='#888888', zorder=1)
_y_txt = _dmsp['DMSP_SUM'].max()
ax1.text(
    2012.5, _y_txt * 0.96,
    'Chevauchement\nDMSP–VIIRS',
    ha='center', va='top', fontsize=7.5,
    color='#555555', fontstyle='italic', fontfamily='serif'
)

# ── Axe X : toutes les années disponibles ────────────────────────────────────
_all_annees = sorted(
    set(_viirs['Annee'].astype(int).tolist()) |
    set(_dmsp['Annee'].astype(int).tolist())
)
ax1.set_xticks(_all_annees)
ax1.set_xticklabels([str(a) for a in _all_annees], rotation=50, ha='right')
ax1.set_xlim(_all_annees[0] - 0.6, _all_annees[-1] + 0.6)

# ── Étiquettes des axes Y ─────────────────────────────────────────────────────
ax1.set_ylabel(
    'DMSP — Somme de luminosité\n(Digital Number)',
    color=_COL_DMSP, fontsize=10, labelpad=6
)
ax2.set_ylabel(
    r'VIIRS — Somme de luminosité rééchantillonnée' '\n'
    r'(nW$\cdot$cm$^{-2}\cdot$sr$^{-1}$)',
    color=_COL_VIIRS, fontsize=10, labelpad=6
)
ax1.set_xlabel('Année', fontsize=10, labelpad=5)

# ── Couleur des ticks selon l'axe ─────────────────────────────────────────────
ax1.tick_params(axis='y', labelcolor=_COL_DMSP)
ax2.tick_params(axis='y', labelcolor=_COL_VIIRS)

# ── Format numérique des ticks Y ─────────────────────────────────────────────
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))

# ── Grille horizontale (axe gauche uniquement) ────────────────────────────────
ax1.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
ax1.set_axisbelow(True)
ax2.yaxis.grid(False)

# ── Spines ────────────────────────────────────────────────────────────────────
ax1.spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)
ax1.spines['left'].set_color(_COL_DMSP)
ax1.spines['left'].set_linewidth(1.0)
ax2.spines['right'].set_color(_COL_VIIRS)
ax2.spines['right'].set_linewidth(1.0)
ax1.spines['bottom'].set_linewidth(0.8)

# ── Titre ─────────────────────────────────────────────────────────────────────
#ax1.set_title(
#    "Évolution de la luminosité nocturne du Nunavut\n"
#    "Données satellitaires DMSP (2000–2013) et VIIRS (2012–2024)",
#    fontsize=11, fontweight='bold', pad=10, fontfamily='serif'
#)

# ── Légende commune ───────────────────────────────────────────────────────────
ax1.legend(
    handles=[l_dmsp, l_viirs],
    loc='upper left',
    fontsize=10,
    framealpha=0.92,
    edgecolor='#CCCCCC',
    borderpad=0.7
)

plt.tight_layout()

# ── Sauvegarde ────────────────────────────────────────────────────────────────
_fig_path = os.path.join(fig_dir, "luminosite_DMSP_VIIRS_Nunavut.png")
plt.savefig(_fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

plt.rcdefaults()
print(f"  ✔ Figure sauvegardée : {_fig_path}")



#%% FIGURES ET TABLEAUX DE DESCRIPTION DES DONNEES  (version amelioree)
# ###############################################################################
# FIGURES ET TABLEAUX DE DESCRIPTION DES DONNEES  (version amelioree)
# ###############################################################################
# ── Style publication ──────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    'font.family'        : 'serif',
    'font.size'          : 12,                     # ↑ 11 → 12
    'axes.titlesize'     : 13,                     # ↑ 13 → 13 (conservé)
    'axes.titleweight'   : 'bold',
    'axes.labelsize'     : 12,                     # ↑ 11 → 12
    'xtick.labelsize'    : 11,                     # ↑ 10 → 11
    'ytick.labelsize'    : 11,                     # ↑ 10 → 11
    'legend.fontsize'    : 10,                     # ↑ 9.5 → 10
    'legend.framealpha'  : 0.93,
    'legend.edgecolor'   : '#cccccc',
    'figure.dpi'         : 150,
    'savefig.dpi'        : 300,
    'axes.spines.top'    : False,
    'axes.spines.right'  : False,
})

def add_grid(ax, axis='y'):
    """Grille horizontale legere."""
    if axis == 'y':
        ax.yaxis.grid(True, ls='--', lw=0.45, alpha=0.4, color='#aaaaaa', zorder=0)
    else:
        ax.xaxis.grid(True, ls='--', lw=0.45, alpha=0.4, color='#aaaaaa', zorder=0)
    ax.set_axisbelow(True)

def shade_event(ax, x0, x1, label, color='#fee090', alpha=0.25, ytext=0.97):
    """Zone ombree pour un evenement (crise, COVID, etc.)."""
    ax.axvspan(x0, x1, color=color, alpha=alpha, zorder=0)
    ax.text((x0 + x1) / 2, ytext, label,
            transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=8,                    # ↑ 7.5 → 8
            color='#555555', style='italic')

def fmt_M(x, _):
    """Formateur axe y en M$."""
    return f'{x:,.0f}'

COULEURS = {
    'Mine_Meadowbank' : '#1b7837',
    'Mine_Baffinland' : '#2166ac',
    'Mine_Hope_Bay'   : '#d6604d',
    'Mine_Meliadine'  : '#762a83',
    'Mine_Goose'      : '#B8860B',
}
LABELS_MINE = {
    'Mine_Meadowbank' : 'Meadowbank (or)',
    'Mine_Baffinland' : 'Baffinland / Mary River (fer)',
    'Mine_Hope_Bay'   : 'Hope Bay (or)',
    'Mine_Meliadine'  : 'Meliadine (or)',
    'Mine_Goose'      : 'Goose / Back River (or)',
}

fig_dir = os.path.join(baseDir, "Figure", "PUR")
tab_dir = os.path.join(baseDir, "Tableau", "PUR")
os.makedirs(fig_dir, exist_ok=True)
os.makedirs(tab_dir, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 : Chronologie des mines — Gantt ameliore
# ══════════════════════════════════════════════════════════════════════════════
mines_gantt = [
    ('Meadowbank',                    2010, 2024, '#1b7837', 'Or',  'Agnico Eagle'),
    ('Hope Bay',                      2017, 2024, '#d6604d', 'Or',  'Agnico Eagle'),
    ('Baffinland / Mary River',       2014, 2024, '#2166ac', 'Fer', 'Baffinland Iron'),
    ('Meliadine',                     2019, 2024, '#762a83', 'Or',  'Agnico Eagle'),
    ('Goose',                         2021, 2024, '#B8860B', 'Or',  'B2Gold (constr. 2021–2024 ; prod. 2025)'),
]

fig1, ax1 = plt.subplots(figsize=(12, 5.0), facecolor='white')
ax1.set_facecolor('#f9f9f9')

for i, (label, debut, fin, coul, mineral, proprio) in enumerate(mines_gantt):
    duree = fin - debut + 1

    # Barre principale
    bar = mpatches.FancyArrow(
        debut, i, duree, 0,
        width=0.42, length_includes_head=True,
        head_width=0.42, head_length=0.4,
        fc=coul, ec='white', lw=0.7, alpha=0.90,
        zorder=3
    )
    ax1.add_patch(bar)

    # Hachure pour Fer
    if mineral == 'Fer':
        rect_h = mpatches.FancyArrow(
            debut, i, duree, 0,
            width=0.42, length_includes_head=True,
            head_width=0.42, head_length=0.4,
            fc='none', ec='white', lw=0.5, alpha=0.35,
            zorder=4, hatch='///'
        )
        ax1.add_patch(rect_h)

    # Nom de la mine (centre de la barre)
    cx = debut + duree / 2
    ax1.text(cx, i, f'{label}  ({mineral.lower()})',
             ha='center', va='center', fontsize=11,               # ↑ 10.5 → 11
             color=_couleur_texte(matplotlib.colors.to_rgba(coul)), fontweight='bold', zorder=5)

    # Annee d'ouverture
    ax1.text(debut - 0.2, i, str(debut),
             ha='right', va='center', fontsize=10,                # ↑ 9.5 → 10
             color=coul, fontweight='bold')

    # Proprietaire (dessous)
    ax1.text(cx, i - 0.32, proprio,
             ha='center', va='center', fontsize=8,                # ↑ 7.5 → 8
             color='#444444', style='italic')

# Grille annuelle legere
for yr in range(2000, 2026, 2):
    ax1.axvline(yr, color='#cccccc', lw=0.55, ls='-', zorder=1)
for yr in range(2001, 2026, 2):
    ax1.axvline(yr, color='#e5e5e5', lw=0.35, ls='-', zorder=1)

# Annee courante
ax1.axvline(2024.5, color='#555555', lw=1.2, ls='--', alpha=0.7, zorder=2)

# Legende mineral
pat_or  = mpatches.Patch(facecolor='#888888', label='Minerai : or', alpha=0.85)
pat_fer = mpatches.Patch(facecolor='#888888', hatch='///', label='Minerai : fer',
                          edgecolor='white', alpha=0.55)
ax1.legend(handles=[pat_or, pat_fer],
           loc='lower right', fontsize=9.5, framealpha=0.92)      # ↑ 9 → 9.5

ax1.set_xlim(1999, 2026)
ax1.set_ylim(-0.65, len(mines_gantt) - 0.35)
ax1.set_yticks([])
ax1.set_xlabel('Année', fontsize=12)                               # ↑ 11 → 12
ax1.spines['left'].set_visible(False)
ax1.spines['bottom'].set_color('#888888')
ax1.xaxis.set_major_locator(mticker.MultipleLocator(2))
ax1.xaxis.set_minor_locator(mticker.MultipleLocator(1))
ax1.tick_params(axis='x', which='minor', length=3, color='#bbbbbb')

#ax1.set_title(
#    'Figure 1 — Chronologie des activités minières au Nunavut (2000–2024)',
#    fontsize=13, pad=12, loc='left')
#fig1.text(0.01, -0.04,
#          'Sources : Agnico Eagle Mines, Baffinland Iron Mines Corp., B2Gold Corp.',
#          fontsize=8.5, color='#666666', style='italic',          # ↑ 8 → 8.5
#          transform=ax1.transAxes)

plt.tight_layout(pad=1.5)
p1 = os.path.join(fig_dir, "fig1_chronologie_mines_gantt.png")
plt.savefig(p1, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Figure 1 enregistree : {p1}")


# ── Palette par mine (ordre : Meadowbank, Meliadine, Hope Bay, Baffinland, Goose) ──
_couleurs_val = [
    [0.00, 0.45, 0.74],  # GPMB - Meadowbank : bleu foncé
    [0.49, 0.18, 0.56],  # GPM  - Meliadine  : violet foncé
    [0.93, 0.69, 0.13],  # GPHB - Hope Bay   : jaune doré
    [0.85, 0.33, 0.10],  # IPB  - Baffinland : orange foncé
    '#B8860B',           # BR   - Goose      : couleur Goose (convention du mémoire)
]
_labels_val = ['Mine Meadowbank', 'Mine Meliadine', 'Mine Hope Bay', 'Mine Baffinland', 'Mine Goose']

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 : Production miniere par mine (2009-2024)
# Rétablie en V44 : le bloc de la V9 avait disparu en V10 (avec la Figure 2).
# ══════════════════════════════════════════════════════════════════════════════
prod_nu = DONNEES_NUNAVUT.copy().sort_values('Annee')

fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14, 5.5), facecolor='white')

# ── Panel A : Or ──────────────────────────────────────────────────────────────
or_data = prod_nu[prod_nu['Annee'] >= 2009].copy()
yrs_or = or_data['Annee'].values
mbk_o  = or_data['GPMB_O'].fillna(0).values / 1e3
mel_o  = or_data['GPM_O'].fillna(0).values  / 1e3
hb_o   = or_data['GPHB_O'].fillna(0).values / 1e3
tot_or = mbk_o + mel_o + hb_o

# Couleurs : palette _couleurs_val des figures de validation (même transparence)
ax3a.bar(yrs_or, mbk_o, label='Meadowbank',
         color=_couleurs_val[0], alpha=0.8, width=0.72, edgecolor='white', lw=0.5, zorder=3)
ax3a.bar(yrs_or, mel_o, bottom=mbk_o, label='Meliadine',
         color=_couleurs_val[1], alpha=0.8, width=0.72, edgecolor='white', lw=0.5, zorder=3)
ax3a.bar(yrs_or, hb_o, bottom=mbk_o + mel_o, label='Hope Bay',
         color=_couleurs_val[2], alpha=0.8, width=0.72, edgecolor='white', lw=0.5, zorder=3)

# Total production (ligne)
ax3a.plot(yrs_or, tot_or, 'k--o', lw=1.6, ms=4.5, zorder=5,
          label='Total or')

# Annotation pic (séparateur de milliers français)
idx_max = int(np.argmax(tot_or))
ax3a.annotate(f'{tot_or[idx_max]:,.0f}'.replace(',', '\u202f') + ' koz',
              xy=(yrs_or[idx_max], tot_or[idx_max]),
              xytext=(yrs_or[idx_max] - 1.5, tot_or[idx_max] * 1.07),
              fontsize=9, color='#222222',
              arrowprops=dict(arrowstyle='->', color='#555555', lw=0.9))

add_grid(ax3a)
ax3a.set_xlabel('Année', fontsize=11)
ax3a.set_ylabel("Production d’or (milliers d’onces)", fontsize=11)
ax3a.set_title("(A) Production aurifère par mine", fontsize=11, fontweight='bold')
ax3a.legend(fontsize=10, framealpha=0.93, loc='upper left')
ax3a.xaxis.set_major_locator(mticker.MultipleLocator(2))
ax3a.tick_params(axis='x', labelsize=9, rotation=45)
ax3a.spines['top'].set_visible(False)
ax3a.spines['right'].set_visible(False)

# ── Panel B : Fer ─────────────────────────────────────────────────────────────
fe_data = prod_nu[prod_nu['Annee'] >= 2014].copy()
yrs_fe  = fe_data['Annee'].values
ipb_t   = fe_data['IPB_T'].fillna(0).values / 1e6

bars_fe = ax3b.bar(yrs_fe, ipb_t,
                   color=_couleurs_val[3], alpha=0.8, width=0.72,
                   edgecolor='white', lw=0.5, zorder=3,
                   label='Baffinland (Mary River)')

# Etiquettes sur chaque barre (virgule décimale)
for bar_r, val_r in zip(bars_fe, ipb_t):
    if val_r > 0:
        ax3b.text(bar_r.get_x() + bar_r.get_width() / 2,
                  bar_r.get_height() + 0.05,
                  f'{val_r:.1f}'.replace('.', ','), ha='center', va='bottom',
                  fontsize=9, color=_couleurs_val[3], fontweight='bold')

add_grid(ax3b)
ax3b.set_xlabel('Année', fontsize=11)

ax3b.set_ylabel('Production de fer (millions de tonnes)', fontsize=11)
ax3b.set_title("(B) Production ferrifère — Baffinland", fontsize=11, fontweight='bold')
ax3b.legend(fontsize=10, framealpha=0.93)
ax3b.xaxis.set_major_locator(mticker.MultipleLocator(1))
ax3b.tick_params(axis='x', labelsize=9, rotation=45)
ax3b.spines['top'].set_visible(False)
ax3b.spines['right'].set_visible(False)

# Titre retiré : la légende LaTeX numérote et titre la figure.
#fig3.suptitle(
#    'Production minière au Nunavut par mine et par type (2009–2024)',
#    fontsize=12, fontweight='bold', y=1.01, fontfamily='serif')
plt.tight_layout()
p3 = os.path.join(fig_dir, "fig3_production_miniere.png")
plt.savefig(p3, dpi=300, bbox_inches='tight', facecolor='white')
print(f"  ✔ Fig. 03 sauvegardée : {p3}")
plt.show()


#%% ANALYSE D'INCERTITUDE MULTI-MODÈLES — STATISTIQUES D'ENSEMBLE
###############################################################################
# Référence méthodologique : Timmermann (2006) « Forecast Combinations »,
#   Handbook of Economic Forecasting ; Steel (2020) « Model Averaging and
#   its Use in Economics », J. Economic Literature.
#
# Contexte : aucun modèle ne constitue la référence absolue (PIB minier
#   non publié par Statistique Canada au niveau des mines individuelles).
#   On mobilise donc un moyennage équipondéré des N modèles disponibles
#   pour chaque cellule (Mine × Année), ce qui fournit :
#     — une estimation centrale robuste (médiane / moyenne)
#     — une mesure d'incertitude inter-modèles (écart-type, CV%, IQR)
#
# Sortie : tableaux Excel + LaTeX + fan charts par mine + carte thermique CV
###############################################################################

import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# 0.  PARAMÈTRES
# ─────────────────────────────────────────────────────────────────────────────
_COLS_PIB    = ['PIB_Emploi', 'PIB_OLS', 'PIB_CHEN', 'PIB_SCORE', 'PIB_SC', 'PIB_DN']
_COLS_TX     = ['TX_Emploi',  'TX_OLS',  'TX_CHEN',  'TX_SCORE',  'TX_SC',  'TX_DN']
_NOMS_MOD    = ['Emploi', 'OLS (MCO)', 'Chen', 'Score pondéré', 'StatCan', 'Luminosité']
# Liste des modèles écrite dans les notes des tableaux d'ensemble (calculée).
_LIB_NOTE_ENS = ', '.join({'OLS (MCO)': 'MCO'}.get(_n, _n) for _n in _NOMS_MOD)

# Couleurs cohérentes avec le reste du mémoire
_C_MINE = {
    'Meadowbank': '#1b7837',
    'Meliadine':  '#762a83',
    'Hope Bay':   '#d6604d',
    'Baffinland': '#2166ac',
    'Goose':      '#B8860B',
}
# Couleurs des modèles pour les fan charts
_C_MOD = {
    'Emploi':        '#2C5F8A',   # bleu acier  — cohérent avec _COULEURS_MODELE
    'OLS (MCO)':     '#C0392B',   # rouge
    'Chen':          '#7D3C98',   # violet
    'Score pondéré': '#D68910',   # ocre doré
    'StatCan':       '#17A589',   # turquoise
    'Luminosité':    '#B03A6B',   # framboise
}

# Forcer la conversion numérique de toutes les colonnes PIB/TX
for _c in _COLS_PIB + _COLS_TX:
    TABLE_COMP[_c] = pd.to_numeric(TABLE_COMP[_c], errors='coerce')

# ─────────────────────────────────────────────────────────────────────────────
# 1.  CALCUL DES STATISTIQUES D'ENSEMBLE
# ─────────────────────────────────────────────────────────────────────────────
def _ens_stats(vals_raw, prefix):
    """
    Calcule les statistiques d'ensemble sur un vecteur (NaN ignorés).
    Retourne un dict avec préfixe pour éviter les collisions de colonnes.
    """
    v = np.array(pd.to_numeric(vals_raw, errors='coerce'), dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return {f'{prefix}N': 0, f'{prefix}Moyenne': np.nan,
                f'{prefix}Mediane': np.nan, f'{prefix}Ecart_type': np.nan,
                f'{prefix}CV_pct': np.nan, f'{prefix}Min': np.nan,
                f'{prefix}Max': np.nan, f'{prefix}Q25': np.nan,
                f'{prefix}Q75': np.nan, f'{prefix}IQR': np.nan}
    mu  = float(np.mean(v))
    sig = float(np.std(v, ddof=0))          # ddof=0 : on mesure la dispersion
                                             # sur la population des modèles
    return {
        f'{prefix}N':          len(v),
        f'{prefix}Moyenne':    mu,
        f'{prefix}Mediane':    float(np.median(v)),
        f'{prefix}Ecart_type': sig,
        f'{prefix}CV_pct':     sig / mu * 100 if mu != 0 else np.nan,
        f'{prefix}Min':        float(np.min(v)),
        f'{prefix}Max':        float(np.max(v)),
        f'{prefix}Q25':        float(np.percentile(v, 25)),
        f'{prefix}Q75':        float(np.percentile(v, 75)),
        f'{prefix}IQR':        float(np.percentile(v, 75) - np.percentile(v, 25)),
    }

# Fenêtre de l'ensemble élargi : années où TOUS les modèles retenus sont
# disponibles. Avant 2009, seuls OLS et Chen existent (Chen ≈ 0 en 2005-2007,
# d'où un CV de 100 % par construction) ; en 2024, seuls Luminosité, OLS et
# Chen. Un ensemble dont la composition change d'une année à l'autre rend le
# CV incomparable entre années. Années calculées, aucune borne en dur.
_tc_ens = TABLE_COMP[TABLE_COMP['Annee'] >= 2005]
_cov_mod_ens = _tc_ens.groupby('Annee')[_COLS_PIB].apply(lambda _d: _d.notna().any())
_ANNEES_ENS = sorted(int(a) for a in _cov_mod_ens.index[_cov_mod_ens.all(axis=1)])
_FEN_ENS = (f"{_ANNEES_ENS[0]}-{_ANNEES_ENS[-1]}" if _ANNEES_ENS else "n.d.")
print(f"  Ensemble élargi : années où les {len(_COLS_PIB)} modèles sont disponibles : "
      f"{_FEN_ENS} ({len(_ANNEES_ENS)} années)")
_TABLE_COMP_2005 = _tc_ens[_tc_ens['Annee'].isin(_ANNEES_ENS)].reset_index(drop=True)

_pib_rows, _tx_rows = [], []
for _, _row in _TABLE_COMP_2005.iterrows():
    _pib_rows.append(_ens_stats(_row[_COLS_PIB].values, 'PIB_'))
    _tx_rows.append( _ens_stats(_row[_COLS_TX].values,  'TX_'))

_DF_PIB = pd.DataFrame(_pib_rows)
_DF_TX  = pd.DataFrame(_tx_rows)

TABLE_ENSEMBLE = pd.concat(
    [_TABLE_COMP_2005[['Annee', 'Mine', 'Mine_Label'] + _COLS_PIB + _COLS_TX]
     .reset_index(drop=True),
     _DF_PIB.reset_index(drop=True),
     _DF_TX .reset_index(drop=True)],
    axis=1
).sort_values(['Mine', 'Annee']).reset_index(drop=True)

# Affichage console récapitulatif — M$
print("\n" + "=" * 105)
print("  STATISTIQUES D'ENSEMBLE — PIB par mine, Nunavut (M$ CAD, base 2017)")
print("  Approche : moyennage équipondéré  |  N = nombre de modèles disponibles par cellule")
print("=" * 105)
_aff_pib = ['Annee', 'Mine_Label', 'PIB_N', 'PIB_Moyenne', 'PIB_Mediane',
            'PIB_Ecart_type', 'PIB_CV_pct', 'PIB_Q25', 'PIB_Q75', 'PIB_Min', 'PIB_Max']
print(TABLE_ENSEMBLE[_aff_pib].to_string(index=False,
      float_format=lambda x: f'{x:,.1f}'))

# Affichage console récapitulatif — % du PIB Nunavut
print("\n" + "=" * 105)
print("  STATISTIQUES D'ENSEMBLE — Part du PIB par mine (% du PIB Nunavut)")
print("  Approche : moyennage équipondéré  |  N = nombre de modèles disponibles par cellule")
print("=" * 105)
_aff_tx = ['Annee', 'Mine_Label', 'TX_N', 'TX_Moyenne', 'TX_Mediane',
           'TX_Ecart_type', 'TX_CV_pct', 'TX_Q25', 'TX_Q75', 'TX_Min', 'TX_Max']
print(TABLE_ENSEMBLE[_aff_tx].to_string(index=False,
      float_format=lambda x: f'{x:,.2f}'))

# ─────────────────────────────────────────────────────────────────────────────
# 2.  TABLEAU RÉCAPITULATIF : CONSENSUS FINAL (N ≥ 2 modèles)
# ─────────────────────────────────────────────────────────────────────────────
_TE2 = TABLE_ENSEMBLE[TABLE_ENSEMBLE['PIB_N'] >= 2].copy()

# Résumé moyen par mine (toutes années) — M$ et %
TABLE_RESUME_MINE = (
    _TE2.groupby('Mine_Label')
    [['PIB_N',
      'PIB_Moyenne', 'PIB_Mediane', 'PIB_Ecart_type', 'PIB_CV_pct', 'PIB_Q25', 'PIB_Q75',
      'TX_Moyenne',  'TX_Mediane',  'TX_Ecart_type',  'TX_CV_pct',  'TX_Q25',  'TX_Q75']]
    .mean()
    .round(2)
    .reset_index()
)
# Ordre canonique des mines (Goose en dernier) plutôt que l'ordre alphabétique
# du groupby ; répercuté sur l'Excel « Resume_par_mine » et le LaTeX (section 8).
_ORDRE_MINES_ENS = ['Meadowbank', 'Meliadine', 'Hope Bay', 'Baffinland', 'Goose']
TABLE_RESUME_MINE = (
    TABLE_RESUME_MINE
    .assign(_ord=lambda d: d['Mine_Label'].map(
        {m: i for i, m in enumerate(_ORDRE_MINES_ENS)}).fillna(99))
    .sort_values('_ord', kind='stable')
    .drop(columns='_ord')
    .reset_index(drop=True)
)

print("\n" + "=" * 95)
print("  RÉSUMÉ PAR MINE — M$ CAD 2017 (moyenne sur toutes années " + _FEN_ENS + ", N ≥ 2 modèles)")
print("=" * 95)
_cols_resume_pib = ['Mine_Label', 'PIB_N', 'PIB_Moyenne', 'PIB_Mediane',
                    'PIB_Ecart_type', 'PIB_CV_pct', 'PIB_Q25', 'PIB_Q75']
print(TABLE_RESUME_MINE[_cols_resume_pib].to_string(
    index=False, float_format=lambda x: f'{x:,.2f}'))

print("\n" + "=" * 95)
print("  RÉSUMÉ PAR MINE — % du PIB Nunavut (moyenne sur toutes années " + _FEN_ENS + ", N ≥ 2 modèles)")
print("=" * 95)
_cols_resume_tx = ['Mine_Label', 'PIB_N', 'TX_Moyenne', 'TX_Mediane',
                   'TX_Ecart_type', 'TX_CV_pct', 'TX_Q25', 'TX_Q75']
print(TABLE_RESUME_MINE[_cols_resume_tx].to_string(
    index=False, float_format=lambda x: f'{x:,.2f}'))

# ─────────────────────────────────────────────────────────────────────────────
# 2 bis. CALCUL DU TOTAL AGRÉGÉ DES 5 MINES (méthode rigoureuse)
#   Pour chaque (Année × Modèle), on SOMME les 5 mines, puis on applique
#   _ens_stats sur les len(_COLS_PIB) sommes annuelles (une par modèle) → l'incertitude
#   est correctement propagée (≠ somme des médianes qui sous-estime la
#   dispersion).
#   Doit être calculé AVANT les exports Excel et LaTeX qui l'utilisent.
#   NB : _MINES_AGG est aussi réutilisé par l'ensemble 3 modèles (_BASE_AGG_3).
# ─────────────────────────────────────────────────────────────────────────────
_MINES_AGG = ['Meadowbank', 'Meliadine', 'Hope Bay', 'Baffinland', 'Goose']
_BASE_AGG  = _TABLE_COMP_2005[_TABLE_COMP_2005['Mine_Label'].isin(_MINES_AGG)]

_TOT_PIB = _BASE_AGG.groupby('Annee')[_COLS_PIB].sum(min_count=1).reset_index()
_TOT_TX  = _BASE_AGG.groupby('Annee')[_COLS_TX ].sum(min_count=1).reset_index()

_tot_rows_pib, _tot_rows_tx = [], []
for _, _r in _TOT_PIB.iterrows():
    _stats = _ens_stats(_r[_COLS_PIB].values, 'PIB_')
    _stats['Annee'] = int(_r['Annee'])
    _tot_rows_pib.append(_stats)
for _, _r in _TOT_TX.iterrows():
    _stats = _ens_stats(_r[_COLS_TX].values, 'TX_')
    _stats['Annee'] = int(_r['Annee'])
    _tot_rows_tx.append(_stats)

ENSEMBLE_TOTAL = (
    pd.DataFrame(_tot_rows_pib)
    .merge(pd.DataFrame(_tot_rows_tx), on='Annee')
    .sort_values('Annee').reset_index(drop=True)
)

# Statistiques pluriannuelles du Total 5 mines (moyennes sur les années
# où N >= 2 modèles sont disponibles).
_ENS_TOT_VALIDES = ENSEMBLE_TOTAL[ENSEMBLE_TOTAL['PIB_N'] >= 2]
_TOTAL_RES = {
    'PIB_N':         _ENS_TOT_VALIDES['PIB_N'].mean(),
    'PIB_Moyenne':   _ENS_TOT_VALIDES['PIB_Moyenne'].mean(),
    'PIB_Mediane':   _ENS_TOT_VALIDES['PIB_Mediane'].mean(),
    'PIB_Ecart_type':_ENS_TOT_VALIDES['PIB_Ecart_type'].mean(),
    'PIB_CV_pct':    _ENS_TOT_VALIDES['PIB_CV_pct'].mean(),
    'PIB_Q25':       _ENS_TOT_VALIDES['PIB_Q25'].mean(),
    'PIB_Q75':       _ENS_TOT_VALIDES['PIB_Q75'].mean(),
    'TX_Moyenne':    _ENS_TOT_VALIDES['TX_Moyenne'].mean(),
    'TX_Mediane':    _ENS_TOT_VALIDES['TX_Mediane'].mean(),
    'TX_Ecart_type': _ENS_TOT_VALIDES['TX_Ecart_type'].mean(),
    'TX_CV_pct':     _ENS_TOT_VALIDES['TX_CV_pct'].mean(),
    'TX_Q25':        _ENS_TOT_VALIDES['TX_Q25'].mean(),
    'TX_Q75':        _ENS_TOT_VALIDES['TX_Q75'].mean(),
}

# ─────────────────────────────────────────────────────────────────────────────
# 3.  EXPORT EXCEL — TABLEAUX COMPLETS
# ─────────────────────────────────────────────────────────────────────────────
_path_ens_xl = os.path.join(tab_dir, "tableau_ensemble_incertitude.xlsx")

# Index par année pour récupérer les valeurs "Total 5 mines" rapidement
_TOT_BY_YEAR = ENSEMBLE_TOTAL.set_index('Annee')

with pd.ExcelWriter(_path_ens_xl, engine='openpyxl') as _xl:

    # Feuille 1 — données longues + lignes "Total 5 mines" (1 par année)
    _tot_long = ENSEMBLE_TOTAL.copy()
    _tot_long.insert(0, 'Mine',       'Total_5_mines')
    _tot_long.insert(1, 'Mine_Label', 'Total 5 mines')
    _ens_long_aug = pd.concat([TABLE_ENSEMBLE, _tot_long],
                              ignore_index=True, sort=False)
    _ens_long_aug.to_excel(_xl, sheet_name='Ensemble_Long', index=False)

    # Feuilles M$ — pivots Annee × Mine (ordre canonique, Goose en dernier)
    #                + colonne 'Total 5 mines'
    for _stat, _lbl in [('PIB_Moyenne',    'Moyenne_M$'),
                        ('PIB_Mediane',    'Mediane_M$'),
                        ('PIB_CV_pct',     'CV_pct_M$'),
                        ('PIB_IQR',        'IQR_M$')]:
        _piv = _TE2.pivot_table(index='Annee', columns='Mine_Label',
                                values=_stat, aggfunc='mean').round(2)
        _piv = _piv.reindex(columns=[m for m in _MINES_AGG if m in _piv.columns])
        _piv['Total 5 mines'] = _TOT_BY_YEAR[_stat].round(2)
        _piv.to_excel(_xl, sheet_name=_lbl)

    # Feuilles % — pivots Annee × Mine (ordre canonique, Goose en dernier)
    #               + colonne 'Total 5 mines'
    for _stat, _lbl in [('TX_Moyenne',     'Moyenne_Pct'),
                        ('TX_Mediane',     'Mediane_Pct'),
                        ('TX_CV_pct',      'CV_pct_Pct'),
                        ('TX_IQR',         'IQR_Pct'),
                        ('TX_Q25',         'Q25_Pct'),
                        ('TX_Q75',         'Q75_Pct')]:
        _piv = _TE2.pivot_table(index='Annee', columns='Mine_Label',
                                values=_stat, aggfunc='mean').round(2)
        _piv = _piv.reindex(columns=[m for m in _MINES_AGG if m in _piv.columns])
        _piv['Total 5 mines'] = _TOT_BY_YEAR[_stat].round(2)
        _piv.to_excel(_xl, sheet_name=_lbl)

    # Résumé par mine (M$ et %) + ligne 'Total 5 mines'
    _tot_resume_row = pd.DataFrame([{
        'Mine_Label': 'Total 5 mines',
        **{_k: _v for _k, _v in _TOTAL_RES.items()}
    }])
    _resume_aug = pd.concat(
        [TABLE_RESUME_MINE, _tot_resume_row],
        ignore_index=True, sort=False
    )
    _resume_aug.to_excel(_xl, sheet_name='Resume_par_mine', index=False)

    # N modèles disponibles par cellule + colonne Total
    _piv_n = TABLE_ENSEMBLE.pivot_table(index='Annee', columns='Mine_Label',
                                        values='PIB_N', aggfunc='mean').round(0)
    _piv_n = _piv_n.reindex(columns=[m for m in _MINES_AGG if m in _piv_n.columns])
    _piv_n['Total 5 mines'] = _TOT_BY_YEAR['PIB_N'].round(0)
    _piv_n.to_excel(_xl, sheet_name='N_modeles')

    # NOUVELLE FEUILLE dédiée — totaux annuels (5 mines agrégées)
    ENSEMBLE_TOTAL.round(2).to_excel(
        _xl, sheet_name='Total_5_mines_annuel', index=False
    )

print(f"\n  ✔ Tableau d'ensemble exporté : {_path_ens_xl}")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  EXPORT LATEX — TABLEAU CONSENSUS (médiane + IQR + CV)
#     Deux fichiers séparés : un pour M$ CAD, un pour % du PIB
# ─────────────────────────────────────────────────────────────────────────────
_path_ens_tex_msc = os.path.join(tab_dir, "tableau_ensemble_incertitude_valeurs.tex")
_path_ens_tex_pct = os.path.join(tab_dir, "tableau_ensemble_incertitude_parts.tex")

_mines_ord_l = [m for m in ['Meadowbank', 'Meliadine', 'Hope Bay', 'Baffinland', 'Goose']
                if m in _TE2['Mine_Label'].unique()]
_annees_l    = sorted(_TE2['Annee'].unique().astype(int))

# ENSEMBLE_TOTAL est déjà calculé plus haut (section 2 bis) avant l'export Excel.

def _write_ens_table_latex(f, TE2, mines_ord, annees, col_med, col_q25, col_q75,
                           col_cv, caption, label, fmt_med, fmt_ic, fmt_cv,
                           total_df=None,
                           tot_col_med=None, tot_col_cv=None,
                           tot_col_q25=None, tot_col_q75=None, compact=False,
                           models_desc="", tot_col_n=None, note_renvoi=None):
    """Génère un tableau LaTeX d'ensemble (médiane + IC50 + CV) pour M$ ou %.

    Si total_df est fourni avec tot_col_med, tot_col_q25, tot_col_q75 et
    tot_col_cv, une colonne 'Total 5 mines' avec 3 sous-colonnes (Médiane,
    IC50, CV%) est ajoutée à droite, symétrique aux colonnes par mine.

    Si compact=True, la mise en page est resserrée (taille de police plus
    petite, espace inter-colonnes réduit, en-tête « Médiane » abrégé en
    « Méd. ») pour un meilleur ajustement à la largeur de page.

    Si tot_col_n est fourni (colonne de comptage de total_df, ex. 'PIB_N'),
    une colonne $|K_t|$ est insérée après l'année : c'est le nombre de modèles
    disponibles cette année-là pour le total des cinq mines (liste de contrôle
    du rapport d'évaluation de juillet 2026).

    Si note_renvoi est fourni (label d'un autre tableau), la note renvoie à ce
    tableau pour la colonne Total au lieu de la définir à nouveau.
    """
    _has_tot = (total_df is not None and tot_col_med is not None
                and tot_col_cv is not None
                and tot_col_q25 is not None and tot_col_q75 is not None)
    _has_n   = (total_df is not None and tot_col_n is not None
                and tot_col_n in total_df.columns)
    _nc   = 1 + (1 if _has_n else 0) + 3 * len(mines_ord) + (3 if _has_tot else 0)
    _cfmt = 'l' + ('c' if _has_n else '') + ('rrr' * len(mines_ord)) + ('rrr' if _has_tot else '')
    _med_lbl = "Méd." if compact else "Médiane"
    _size    = "\\scriptsize" if compact else "\\footnotesize"
    f.write("\\begin{table}[htbp]\n\\centering\n")
    f.write(_size + "\n")
    if compact:
        f.write("\\setlength{\\tabcolsep}{3pt}\n")
    f.write(f"\\caption{{{caption}}}\n")
    f.write(f"\\label{{{label}}}\n")
    # 5 mines + Total = 19 colonnes : au-delà de 16 colonnes, le tableau est
    # réduit à la largeur du texte (nécessite \usepackage{graphicx}).
    if _nc > 16:
        f.write("\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n")
    f.write(f"\\begin{{tabular}}{{{_cfmt}}}\n\\hline\\hline\n")
    # En-tête niveau 1
    f.write("\\multirow{2}{*}{Année}")
    if _has_n:
        f.write(" & \\multirow{2}{*}{$|K_t|$}")
    for _m in mines_ord:
        f.write(f" & \\multicolumn{{3}}{{c}}{{{_m}}}")
    if _has_tot:
        f.write(" & \\multicolumn{3}{c}{Total}")
    f.write(" \\\\\n")
    # En-tête niveau 2
    f.write(" " * 22)
    if _has_n:
        f.write(" & ")
    for _ in mines_ord:
        f.write(f" & {_med_lbl} & IC$_{{50}}$ & CV\\,\\%")
    if _has_tot:
        f.write(f" & {_med_lbl} & IC$_{{50}}$ & CV\\,\\%")
    f.write(" \\\\\n\\hline\n")
    # Données
    for _yr in annees:
        _sub  = TE2[TE2['Annee'] == _yr]
        _line = str(int(_yr))
        if _has_n:
            _rn = total_df[total_df['Annee'] == _yr]
            _nv = _rn[tot_col_n].values[0] if not _rn.empty else np.nan
            _line += " & " + ("---" if pd.isna(_nv) else str(int(_nv)))
        for _m in mines_ord:
            _r = _sub[_sub['Mine_Label'] == _m]
            if _r.empty or _r['PIB_N'].values[0] < 2:
                _line += " & --- & --- & ---"
            else:
                _med = _r[col_med].values[0]
                _q25 = _r[col_q25].values[0]
                _q75 = _r[col_q75].values[0]
                _cv  = _r[col_cv ].values[0]
                _ic  = f"[{fmt_ic(_q25)}\\,;\\,{fmt_ic(_q75)}]"
                _line += f" & {fmt_med(_med)} & {_ic} & {fmt_cv(_cv)}"
        if _has_tot:
            _rt = total_df[total_df['Annee'] == _yr]
            if _rt.empty or pd.isna(_rt[tot_col_med].values[0]):
                _line += " & --- & --- & ---"
            else:
                _q25_t = _rt[tot_col_q25].values[0]
                _q75_t = _rt[tot_col_q75].values[0]
                _ic_t  = f"[{fmt_ic(_q25_t)}\\,;\\,{fmt_ic(_q75_t)}]"
                _line += (f" & {fmt_med(_rt[tot_col_med].values[0])}"
                          f" & {_ic_t}"
                          f" & {fmt_cv(_rt[tot_col_cv].values[0])}")
        _line += " \\\\\n"
        f.write(_line)
    f.write("\\hline\\hline\n")
    # Note placée sous le tableau, hors du tabular et du \resizebox : elle garde sa
    # taille de police (\footnotesize, comme les autres notes) et la largeur du texte,
    # sans élargir la dernière colonne.
    # Constats calculés sur les cellules affichées : cellules « --- » (N < 2, ou CV
    # non défini quand la moyenne des modèles est nulle) et |K_t| de chaque mine
    _sub_aff = TE2[TE2['Annee'].isin(annees) & TE2['Mine_Label'].isin(mines_ord)
                   & (TE2['PIB_N'] >= 2)]
    _cell_manq = len(_sub_aff) < len(annees) * len(mines_ord)
    _tir_n  = _cell_manq
    _tir_cv = bool((_sub_aff[col_med].notna() & _sub_aff[col_cv].isna()).any())
    if _has_tot:
        _tot_aff = total_df[total_df['Annee'].isin(annees)]
        _tir_n  = (_tir_n or len(_tot_aff) < len(annees)
                   or bool(_tot_aff[tot_col_med].isna().any()))
        _tir_cv = _tir_cv or bool((_tot_aff[tot_col_med].notna()
                                   & _tot_aff[tot_col_cv].isna()).any())
    # « --- » du CV précisé dans sa définition ; « --- » faute de deux modèles, à la suite
    _txt_cv = ("CV : coefficient de variation inter-modèles, en \\%"
               + (" (« --- » si la moyenne est nulle)" if _tir_cv else "")
               + (" ; « --- » : moins de deux modèles disponibles" if _tir_n else "") + ". ")
    _note_k = ""
    if _has_n:
        _ncol_k = tot_col_n if tot_col_n in TE2.columns else 'PIB_N'
        _k_moins = _cell_manq or bool((_sub_aff[_ncol_k].values < _sub_aff['Annee'].map(
            total_df.set_index('Annee')[tot_col_n]).values).any())
        _note_k = ("$|K_t|$ : nombre de modèles disponibles l'année $t$"
                   + (" pour le total des cinq mines (il peut être plus faible pour une "
                      "mine prise isolément)" if _k_moins else "") + " ; ")
    # Méd. : en-tête abrégé du mode compact, défini dans la note
    _note_med = "Méd. : médiane des estimations des modèles disponibles ; " if compact else ""
    # Colonne Total : définie ici, ou par renvoi au tableau qui la définit
    _note_tot = ""
    if _has_tot:
        _note_tot = ("Total : comme au tableau~\\ref{" + note_renvoi + "}." if note_renvoi
                     else "Total : statistiques calculées sur la somme des cinq mines de "
                          "chaque modèle (section~\\ref{subsec:agregation}).")
    f.write("\\end{tabular}\n")
    if _nc > 16:
        f.write("}\n")
    f.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize "
            f"\\textit{{Note :}} {models_desc}{_note_k}{_note_med}"
            "IC$_{50}$ : intervalle interquartile [Q25\\,;\\,Q75] ; "
            f"{_txt_cv}{_note_tot}"
            "\n\\end{minipage}\n")
    f.write("\\end{table}\n\n")

# ── Fichier 1 : M$ CAD 2017 ───────────────────────────────────────────────
with open(_path_ens_tex_msc, 'w', encoding='utf-8') as _f:
    _write_ens_table_latex(
        _f, _TE2, _mines_ord_l, _annees_l,
        col_med='PIB_Mediane', col_q25='PIB_Q25', col_q75='PIB_Q75', col_cv='PIB_CV_pct',
        caption="Statistiques d'ensemble du PIB par mine --- Nunavut "
                "(M\\$ CAD, base 2017)",
        label="tab:ensemble_pib_msca",
        fmt_med=lambda v: _fmt_fr(v, 0),
        fmt_ic =lambda v: _fmt_fr(v, 0),
        fmt_cv =lambda v: _fmt_fr(v, 1),
        total_df=ENSEMBLE_TOTAL,
        tot_col_med='PIB_Mediane', tot_col_cv='PIB_CV_pct',
        tot_col_q25='PIB_Q25', tot_col_q75='PIB_Q75',
        tot_col_n='PIB_N',
        compact=True,
        models_desc=("Moyennage équipondéré entre $N$ modèles "
                     "(" + _LIB_NOTE_ENS + "). ")
    )
print(f"  ✔ Tableau LaTeX exporté (M$) : {_path_ens_tex_msc}")

# ── Fichier 2 : % du PIB Nunavut ──────────────────────────────────────────
with open(_path_ens_tex_pct, 'w', encoding='utf-8') as _f:
    _write_ens_table_latex(
        _f, _TE2, _mines_ord_l, _annees_l,
        col_med='TX_Mediane', col_q25='TX_Q25', col_q75='TX_Q75', col_cv='TX_CV_pct',
        caption="Statistiques d'ensemble de la part du PIB par mine --- Nunavut "
                "(\\% du PIB territorial)",
        label="tab:ensemble_pib_pct",
        fmt_med=lambda v: _fmt_fr(v, 1),
        fmt_ic =lambda v: _fmt_fr(v, 1),
        fmt_cv =lambda v: _fmt_fr(v, 1),
        total_df=ENSEMBLE_TOTAL,
        tot_col_med='TX_Mediane', tot_col_cv='TX_CV_pct',
        tot_col_q25='TX_Q25', tot_col_q75='TX_Q75',
        tot_col_n='TX_N',
        compact=True,
        models_desc=("Moyennage équipondéré entre $N$ modèles "
                     "(" + _LIB_NOTE_ENS + "). ")
    )
print(f"  ✔ Tableau LaTeX exporté (%) : {_path_ens_tex_pct}")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  FAN CHARTS — UN PAR MINE (style Banque du Canada / FMI)
#      Bandes d'incertitude : [Min ; Max] (clair) + [Q25 ; Q75] (foncé)
#      Ligne centrale : médiane (trait plein) + moyenne (tirets)
#      Points : estimations individuelles de chaque modèle
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        12,
    'axes.titlesize':   13,
    'axes.labelsize':   12,
    'xtick.labelsize':  11,
    'ytick.labelsize':  11,
    'axes.linewidth':   0.8,
    'axes.edgecolor':   '#333333',
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'grid.color':       '#CCCCCC',
    'grid.linewidth':   0.6,
})

_mines_fan  = [m for m in ['Meadowbank', 'Meliadine', 'Hope Bay', 'Baffinland', 'Goose']
               if m in TABLE_ENSEMBLE['Mine_Label'].unique()]
_col_pib_mod = dict(zip(_NOMS_MOD, _COLS_PIB))

fig_fan, axes_fan = plt.subplots(3, 2, figsize=(16, 16), facecolor='white')
# 5 mines sur une grille 3×2 : masquer la ou les cases inutilisées (6e case)
for _ax_vide in axes_fan.flatten()[len(_mines_fan):]:
    _ax_vide.axis('off')
#fig_fan.suptitle(
#    "Estimations du PIB par mine — Nunavut (M\\$ CAD, base 2017)\\n"
#    "Fan chart : bandes d'incertitude inter-modèles (moyennage équipondré)",
#    fontsize=14, fontweight='bold', y=1.01, fontfamily='serif'
#)

for _ax, _mine in zip(axes_fan.flatten(), _mines_fan):

    _c  = _C_MINE.get(_mine, '#444444')
    _dm = TABLE_ENSEMBLE[TABLE_ENSEMBLE['Mine_Label'] == _mine].sort_values('Annee')
    _dm = _dm[_dm['PIB_N'] >= 1].reset_index(drop=True)

    if _dm.empty:
        _ax.set_visible(False)
        continue

    _ann = _dm['Annee'].values.astype(int)

    # ── Bande [Min ; Max] ────────────────────────────────────────
    _ax.fill_between(_ann, _dm['PIB_Min'], _dm['PIB_Max'],
                     color=_c, alpha=0.12, label='[Min ; Max]', zorder=2)

    # ── Bande [Q25 ; Q75] ────────────────────────────────────────
    _ax.fill_between(_ann,
                     _dm['PIB_Q25'].where(_dm['PIB_N'] >= 2),
                     _dm['PIB_Q75'].where(_dm['PIB_N'] >= 2),
                     color=_c, alpha=0.28,
                     label='IC$_{50}$ [Q25 ; Q75]', zorder=3)

    # ── Ligne Médiane ─────────────────────────────────────────────
    _mask_med = _dm['PIB_N'] >= 1
    _ax.plot(_ann[_mask_med], _dm.loc[_mask_med, 'PIB_Mediane'],
             color=_c, linewidth=2.4, linestyle='-', zorder=5,
             marker='o', markersize=5, markeredgecolor='white', markeredgewidth=0.5,
             label='Médiane')

    # ── Ligne Moyenne ───────────────────────────────────────────
    _mask_moy = _dm['PIB_N'] >= 2
    _ax.plot(_ann[_mask_moy], _dm.loc[_mask_moy, 'PIB_Moyenne'],
             color=_c, linewidth=1.6, linestyle='--', zorder=4, alpha=0.85,
             label='Moyenne')

    # ── Points individuels — chaque modèle ───────────────────────────
    for _nom_m, _col_m in _col_pib_mod.items():
        _dm_mod = TABLE_ENSEMBLE[
            (TABLE_ENSEMBLE['Mine_Label'] == _mine) &
            TABLE_ENSEMBLE[_col_m].notna()
        ].sort_values('Annee')
        if _dm_mod.empty:
            continue
        _ax.scatter(
            _dm_mod['Annee'], _dm_mod[_col_m],
            color=_C_MOD.get(_nom_m, '#888888'),
            s=28, alpha=0.75, zorder=6,
            marker='D', linewidths=0.4, edgecolors='white',
            label=_nom_m
        )

    # ── Mise en forme ─────────────────────────────────────────────
    _ax.set_title(_mine, fontsize=12, fontweight='bold',
                  color=_c, pad=6, fontfamily='serif')
    _ax.set_xlabel('Année', fontsize=12, labelpad=5)
    _ax.set_ylabel('PIB estimé (M\\$ CAD, base 2017)', fontsize=12, labelpad=5)
    _ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: _fr(v))
    )
    _ax.set_ylim(bottom=0)
    _ax.xaxis.set_major_locator(mticker.MultipleLocator(3))
    _ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
    _ax.tick_params(axis='x', labelrotation=45)
    _ax.spines['top'].set_visible(False)
    _ax.spines['right'].set_visible(False)
    _ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
    _ax.set_axisbelow(True)
    _ax.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC',
               ncol=2, loc='upper left', borderpad=0.5, handlelength=1.4)

plt.tight_layout(h_pad=3.5, w_pad=3.0)
_fp_fan = os.path.join(fig_dir, "fan_chart_PIB_ensemble_mines.png")
plt.savefig(_fp_fan, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Fan chart M$ exporté : {_fp_fan}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  CARTE THERMIQUE DU CV% (incertitude inter-modèles)
#     Chaque cellule = dispersion relative des N modèles disponibles
#     Vert = consensus fort, Rouge = divergence forte entre modèles
# ─────────────────────────────────────────────────────────────────────────────

_piv_cv_heat = TABLE_ENSEMBLE.pivot_table(
    index='Mine_Label', columns='Annee',
    values='PIB_CV_pct', aggfunc='mean'
).reindex(index=_mines_fan)

# Réindexer sur les mines disponibles
_mines_heat = [m for m in _mines_fan if m in _piv_cv_heat.index]
_piv_cv_heat = _piv_cv_heat.reindex(index=_mines_heat)

# Colonnes alignées sur celles du pivot des CV (lecture par position plus bas)
_piv_n_heat = TABLE_ENSEMBLE.pivot_table(
    index='Mine_Label', columns='Annee',
    values='PIB_N', aggfunc='mean'
).reindex(index=_mines_heat, columns=_piv_cv_heat.columns)

fig_heat, ax_heat = plt.subplots(
    figsize=(max(12, len(_piv_cv_heat.columns) * 0.65), 5.5),   # 5 lignes (mines)
    facecolor='white'
)

_cv_vals = _piv_cv_heat.values.astype(float)
_vmax    = np.nanpercentile(_cv_vals, 95)   # borne supérieure (robuste aux extrêmes)

_im = ax_heat.imshow(
    _cv_vals,
    aspect='auto',
    cmap='RdYlGn_r',        # vert = faible CV (accord), rouge = fort CV (désaccord)
    vmin=0, vmax=max(_vmax, 50),
    interpolation='nearest'
)

# Annotations dans chaque cellule
_n_rows, _n_cols = _cv_vals.shape
for _r in range(_n_rows):
    for _cl in range(_n_cols):
        _val_cv = _cv_vals[_r, _cl]
        _val_n  = _piv_n_heat.values[_r, _cl] if not _piv_n_heat.empty else np.nan
        if np.isnan(_val_cv):
            _txt = '—'
            _col_txt = '#595959'
        else:
            _txt = f'{_fr(_val_cv)} %\n(N={int(_val_n)})'
            _col_txt = _couleur_texte(_im.cmap(_im.norm(_val_cv)))
        ax_heat.text(_cl, _r, _txt, ha='center', va='center',
                     fontsize=7.5, color=_col_txt, fontfamily='serif')

# Axes
ax_heat.set_xticks(range(_n_cols))
ax_heat.set_xticklabels(
    [str(int(c)) for c in _piv_cv_heat.columns],
    rotation=55, ha='right', fontsize=9
)
ax_heat.set_yticks(range(_n_rows))
ax_heat.set_yticklabels(_mines_heat, fontsize=10, fontfamily='serif')

_cbar = plt.colorbar(_im, ax=ax_heat, pad=0.015, fraction=0.025)
_cbar.set_label("Coefficient de variation (%)", fontsize=10, fontfamily='serif')
_cbar.ax.tick_params(labelsize=9)

ax_heat.set_title(
#    "Incertitude inter-modèles — Coefficient de variation du PIB estimé par mine (%)\n"
    "Vert : fort consensus entre modèles  |  Rouge : forte divergence  |  N : nombre de modèles",
    fontsize=12, fontweight='bold', pad=8, fontfamily='serif'
)
ax_heat.set_xlabel('Année', fontsize=12, labelpad=6)

plt.tight_layout()
_fp_heat = os.path.join(fig_dir, "heatmap_CV_incertitude_modeles.png")
plt.savefig(_fp_heat, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Carte thermique CV exportée : {_fp_heat}")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  GRAPHIQUE RÉCAPITULATIF — ESTIMATION CONSENSUS TOUTES MINES
#     Barres empilées (médiane) + barres d'erreur [Q25 ; Q75] + CV moyen
# ─────────────────────────────────────────────────────────────────────────────

_TE3 = TABLE_ENSEMBLE[
    (TABLE_ENSEMBLE['PIB_N'] >= 2) &
    (TABLE_ENSEMBLE['Mine_Label'].isin(_mines_fan))
].copy()

# PIB total toutes mines : somme des médianes + propagation de l'incertitude
_agg_tot = (
    _TE3.groupby('Annee')
    .agg(
        PIB_Mediane_tot   = ('PIB_Mediane', 'sum'),
        PIB_Q25_tot       = ('PIB_Q25',     'sum'),
        PIB_Q75_tot       = ('PIB_Q75',     'sum'),
        PIB_CV_moy        = ('PIB_CV_pct',  'mean'),
        N_mines           = ('Mine_Label',  'count'),
    )
    .reset_index()
    .sort_values('Annee')
)

fig_rec, (ax_rec, ax_cv) = plt.subplots(
    2, 1, figsize=(14, 9), facecolor='white',
    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.35}
)

# ── Panneau supérieur : barres empilées par mine ───────────────────────────
_bottom = np.zeros(
    len(_TE3['Annee'].unique())
)
_annees_rec = sorted(_TE3['Annee'].unique().astype(int))
_x_rec      = np.arange(len(_annees_rec))

for _mine in _mines_fan:
    _dm_r = (
        _TE3[_TE3['Mine_Label'] == _mine]
        .set_index('Annee')
        .reindex(_annees_rec)
    )
    _vals = _dm_r['PIB_Mediane'].fillna(0).values
    _err_lo = (_dm_r['PIB_Mediane'] - _dm_r['PIB_Q25']).fillna(0).values
    _err_hi = (_dm_r['PIB_Q75']     - _dm_r['PIB_Mediane']).fillna(0).values
    _c_r    = _C_MINE.get(_mine, '#888888')

    _bars = ax_rec.bar(
        _x_rec, _vals,
        bottom=_bottom,
        color=_c_r, alpha=0.82, edgecolor='white', linewidth=0.3,
        width=0.70, zorder=3, label=_mine
    )
    # Barres d'erreur centrées sur le haut de chaque segment
    ax_rec.errorbar(
        _x_rec, _bottom + _vals,
        yerr=[_err_lo, _err_hi],
        fmt='none', ecolor=_c_r, elinewidth=1.2,
        capsize=3, capthick=1.0, alpha=0.70, zorder=4
    )
    _bottom = _bottom + _vals

# Ligne du total : médiane inter-modèles du total 5 mines (ENSEMBLE_TOTAL),
# c.-à-d. la colonne « Total » des tableaux d'ensemble ; le sommet des barres
# (somme des médianes par mine) s'en écarte, la médiane n'étant pas additive.
ax_rec.plot(
    _x_rec, _TOT_BY_YEAR.reindex(_annees_rec)['PIB_Mediane'].values,
    color='#222222', linewidth=1.8, linestyle='--',
    marker='D', markersize=4.5,
    markeredgecolor='white', markeredgewidth=0.5,
    zorder=5, label='Total 5 mines (médiane des totaux)'
)

ax_rec.set_xticks(_x_rec)
ax_rec.set_xticklabels([str(a) for a in _annees_rec], rotation=50, ha='right')
ax_rec.set_xlim(-0.55, len(_annees_rec) - 0.45)
ax_rec.set_ylim(bottom=0)
ax_rec.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
ax_rec.set_ylabel('PIB estimé — médiane (M\$ CAD, base 2017)', fontsize=12, labelpad=5)
#ax_rec.set_title(
#    "Estimation consensus du PIB par mine — Nunavut\n"
#    "Médiane inter-modèles + barres d'erreur [Q25\,;\,Q75]",
#    fontsize=13, fontweight='bold', pad=8, fontfamily='serif'
#)
ax_rec.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC',
              ncol=2, loc='upper left')
ax_rec.spines['top'].set_visible(False)
ax_rec.spines['right'].set_visible(False)
ax_rec.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
ax_rec.set_axisbelow(True)

# ── Panneau inférieur : CV moyen (accord inter-modèles) ───────────────────
_cv_rec = _agg_tot.set_index('Annee').reindex(_annees_rec)['PIB_CV_moy'].values
_colors_cv = ['#27AE60' if v < 20 else ('#F39C12' if v < 40 else '#C0392B')
              for v in np.nan_to_num(_cv_rec, nan=0)]

ax_cv.bar(_x_rec, _cv_rec, color=_colors_cv, alpha=0.82,
          edgecolor='white', linewidth=0.3, width=0.70, zorder=3)
ax_cv.axhline(20, color='#27AE60', linewidth=1.0, linestyle='--',
              alpha=0.7, label='Seuil 20 % (accord fort)')
ax_cv.axhline(40, color='#C0392B', linewidth=1.0, linestyle='--',
              alpha=0.7, label='Seuil 40 % (divergence)')
ax_cv.set_xticks(_x_rec)
ax_cv.set_xticklabels([str(a) for a in _annees_rec], rotation=50, ha='right')
ax_cv.set_xlim(-0.55, len(_annees_rec) - 0.45)
ax_cv.set_ylim(bottom=0)
ax_cv.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v) + ' %'))
ax_cv.set_ylabel('CV moyen (%)', fontsize=12, labelpad=5)
ax_cv.set_title('Incertitude inter-modèles (CV moyen, toutes mines)', fontsize=11)
ax_cv.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC', loc='upper right')
ax_cv.spines['top'].set_visible(False)
ax_cv.spines['right'].set_visible(False)
ax_cv.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
ax_cv.set_axisbelow(True)

plt.tight_layout()
_fp_rec = os.path.join(fig_dir, "fig_consensus_PIB_mines_ensemble.png")
plt.savefig(_fp_rec, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Graphique consensus exporté : {_fp_rec}")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  EXPORT LATEX — TABLEAU RÉSUMÉ PAR MINE (pour le corps du mémoire)
# ─────────────────────────────────────────────────────────────────────────────
_path_res_tex = os.path.join(tab_dir, "tableau_resume_ensemble_mine.tex")

_note_mod = (', '.join({'OLS (MCO)': 'MCO log-log'}.get(_n, _n) for _n in _NOMS_MOD)
             + ". "
             "Chaque colonne est la moyenne, sur "
             + str(int(_TE2['Annee'].min())) + "--" + str(int(_TE2['Annee'].max()))
             + ", de la statistique inter-modèles annuelle : le CV est la moyenne des "
             "CV annuels ($\\sigma/\\mu \\times 100$), et non le rapport des colonnes "
             "Écart-type et Moyenne. "
             "$N_{\\text{moy}}$ = nombre moyen de modèles disponibles par année. "
             "« Total 5 mines » = recalcul d'ensemble sur la somme des 5 "
             "mines modèle par modèle (puis moyenne pluriannuelle).")

# _TOTAL_RES est déjà calculé plus haut (section 2 bis) avant l'export Excel.

with open(_path_res_tex, 'w', encoding='utf-8') as _f:

    # ── Table A : M$ CAD 2017 ──────────────────────────────────────────────
    _f.write("\\begin{table}[htbp]\n\\centering\n")
    _f.write("\\caption{Statistiques descriptives des estimations du PIB par mine "
             "--- Nunavut (M\\$ CAD, base 2017)}\n")
    _f.write("\\label{tab:resume_ensemble_mine_msc}\n")
    _f.write("\\begin{tabular}{lrrrrrrr}\n\\hline\\hline\n")
    _f.write("Mine & $N_{\\text{moy}}$ & Moyenne & Médiane & "
             "Écart-type & CV\\,\\% & Q25 & Q75 \\\\\n")
    _f.write(" & & \\multicolumn{6}{c}{(M\\$ CAD, base 2017)} \\\\\n")
    _f.write("\\hline\n")
    for _, _r in TABLE_RESUME_MINE.iterrows():
        _f.write(
            f"{_r['Mine_Label']} & {_fmt_fr(_r['PIB_N'], 1)} & "
            f"{_fmt_fr(_r['PIB_Moyenne'], 1)} & {_fmt_fr(_r['PIB_Mediane'], 1)} & "
            f"{_fmt_fr(_r['PIB_Ecart_type'], 1)} & {_fmt_fr(_r['PIB_CV_pct'], 1)} & "
            f"{_fmt_fr(_r['PIB_Q25'], 1)} & {_fmt_fr(_r['PIB_Q75'], 1)} \\\\\n"
        )
    # Ligne Total 5 mines
    _f.write("\\hline\n")
    _f.write(
        f"\\textbf{{Total 5 mines}} & {_fmt_fr(_TOTAL_RES['PIB_N'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES['PIB_Moyenne'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES['PIB_Mediane'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES['PIB_Ecart_type'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES['PIB_CV_pct'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES['PIB_Q25'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES['PIB_Q75'], 1)} \\\\\n"
    )
    _f.write("\\hline\\hline\n")
    _f.write("\\end{tabular}\n\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize "
             "\\textit{Note :} " + _note_mod + "\n\\end{minipage}\n\\end{table}\n\n")

    # ── Table B : % du PIB Nunavut ─────────────────────────────────────────
    _f.write("\\begin{table}[htbp]\n\\centering\n")
    _f.write("\\caption{Statistiques descriptives de la part du PIB par mine "
             "--- Nunavut (\\% du PIB territorial)}\n")
    _f.write("\\label{tab:resume_ensemble_mine_pct}\n")
    _f.write("\\begin{tabular}{lrrrrrrr}\n\\hline\\hline\n")
    _f.write("Mine & $N_{\\text{moy}}$ & Moyenne & Médiane & "
             "Écart-type & CV\\,\\% & Q25 & Q75 \\\\\n")
    _f.write(" & & \\multicolumn{6}{c}{(\\% du PIB Nunavut)} \\\\\n")
    _f.write("\\hline\n")
    for _, _r in TABLE_RESUME_MINE.iterrows():
        _f.write(
            f"{_r['Mine_Label']} & {_fmt_fr(_r['PIB_N'], 1)} & "
            f"{_fmt_fr(_r['TX_Moyenne'], 2)} & {_fmt_fr(_r['TX_Mediane'], 2)} & "
            f"{_fmt_fr(_r['TX_Ecart_type'], 2)} & {_fmt_fr(_r['TX_CV_pct'], 1)} & "
            f"{_fmt_fr(_r['TX_Q25'], 2)} & {_fmt_fr(_r['TX_Q75'], 2)} \\\\\n"
        )
    # Ligne Total 5 mines
    _f.write("\\hline\n")
    _f.write(
        f"\\textbf{{Total 5 mines}} & {_fmt_fr(_TOTAL_RES['PIB_N'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES['TX_Moyenne'], 2)} & "
        f"{_fmt_fr(_TOTAL_RES['TX_Mediane'], 2)} & "
        f"{_fmt_fr(_TOTAL_RES['TX_Ecart_type'], 2)} & "
        f"{_fmt_fr(_TOTAL_RES['TX_CV_pct'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES['TX_Q25'], 2)} & "
        f"{_fmt_fr(_TOTAL_RES['TX_Q75'], 2)} \\\\\n"
    )
    _f.write("\\hline\\hline\n")
    _f.write("\\end{tabular}\n\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize "
             "\\textit{Note :} " + _note_mod + "\n\\end{minipage}\n\\end{table}\n")

print(f"  ✔ Tableau LaTeX résumé par mine exporté : {_path_res_tex}")

# ─────────────────────────────────────────────────────────────────────────────
# 9.  RÉCAPITULATIF CONSOLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("  ANALYSE D'INCERTITUDE MULTI-MODÈLES — FICHIERS GÉNÉRÉS")
print("=" * 80)
print(f"  Excel  : {_path_ens_xl}")
print(f"  LaTeX  : {_path_ens_tex_msc}")
print(f"  LaTeX  : {_path_ens_tex_pct}")
print(f"  LaTeX  : {_path_res_tex}")
print(f"  Figure : {_fp_fan}")
print(f"  Figure : {_fp_heat}")
print(f"  Figure : {_fp_rec}")
print("=" * 80)
print("\n  Statistiques d'ensemble — résumé global :")
print(f"  • Modèles inclus : {', '.join(_NOMS_MOD)}")
print(f"  • CV moyen (toutes mines, toutes années) : "
      f"{TABLE_ENSEMBLE['PIB_CV_pct'].mean():.1f}%")
_best_agree = TABLE_ENSEMBLE.loc[TABLE_ENSEMBLE['PIB_CV_pct'].idxmin()]
print(f"  • Meilleur accord : {_best_agree['Mine_Label']} "
      f"en {int(_best_agree['Annee'])} "
      f"(CV = {_best_agree['PIB_CV_pct']:.1f}%)")
_worst_agree = TABLE_ENSEMBLE.dropna(subset=['PIB_CV_pct']).loc[
    TABLE_ENSEMBLE.dropna(subset=['PIB_CV_pct'])['PIB_CV_pct'].idxmax()
]
print(f"  • Plus forte divergence : {_worst_agree['Mine_Label']} "
      f"en {int(_worst_agree['Annee'])} "
      f"(CV = {_worst_agree['PIB_CV_pct']:.1f}%)")
print("=" * 80)
plt.rcdefaults()
plt.show()


#%% ENSEMBLE 3-MODÈLES PRINCIPAUX — RÉSULTAT PRINCIPAL
###############################################################################
# Restriction de l'analyse d'incertitude aux trois modèles retenus comme
# résultat principal (cinq mines : Meadowbank, Meliadine, Hope Bay,
# Baffinland, Goose) :
#   - Emploi     : marché du travail (salaires × main-d'œuvre minière)
#   - StatCan    : comptabilité nationale (VAOA répartie entre les mines
#                  d'or productrices par leurs parts de production, VAF pour
#                  Baffinland, et SAMP allouée à chaque mine par sa part des
#                  dépenses d'investissement DI ; Goose = part de SAMP seule)
#   - Luminosité : imagerie satellitaire (allocation de la VAOA et du SAM
#                  par les parts de luminosité VIIRS de chaque mine)
#
# OLS, Chen et Score sont écartés du calcul principal : OLS est une
# régression log-log sur le DN VIIRS; Chen alloue via VIIRS; Score est un
# composite des autres inputs (Emploi + VIIRS + production).
#
# Sortie : tableaux Excel/LaTeX et figures avec le suffixe _3mod
###############################################################################

_COLS_PIB_3 = ['PIB_Emploi', 'PIB_SC', 'PIB_DN']
_COLS_TX_3  = ['TX_Emploi',  'TX_SC',  'TX_DN']
_NOMS_MOD_3 = ['Emploi', 'StatCan', 'Luminosité']

# ── 1. Calcul des statistiques d'ensemble sur 3 modèles ─────────────────────
# Fenêtre arrêtée à 2023 : en 2024, seule la Luminosité est disponible
# (Emploi et StatCan s'arrêtent en 2023), N = 1 et le CV vaut 0 par
# construction. Toutes les sorties de cette section (Excel, LaTeX, figures,
# console) héritent de cette borne.
_AN_MAX_ENS_3 = 2023
_TC2005_3 = TABLE_COMP[(TABLE_COMP['Annee'] >= 2005)
                       & (TABLE_COMP['Annee'] <= _AN_MAX_ENS_3)
                       ].reset_index(drop=True)

_pib_rows_3, _tx_rows_3 = [], []
for _, _row in _TC2005_3.iterrows():
    _pib_rows_3.append(_ens_stats(_row[_COLS_PIB_3].values, 'PIB_'))
    _tx_rows_3.append( _ens_stats(_row[_COLS_TX_3].values,  'TX_'))

TABLE_ENSEMBLE_3 = pd.concat(
    [_TC2005_3[['Annee', 'Mine', 'Mine_Label'] + _COLS_PIB_3 + _COLS_TX_3]
     .reset_index(drop=True),
     pd.DataFrame(_pib_rows_3).reset_index(drop=True),
     pd.DataFrame(_tx_rows_3).reset_index(drop=True)],
    axis=1
).sort_values(['Mine', 'Annee']).reset_index(drop=True)

# Affichage console — M$
print("\n" + "=" * 105)
print("  ENSEMBLE 3 MODÈLES PRINCIPAUX — PIB par mine, Nunavut (M$ CAD, base 2017)")
print("  Modèles : Emploi, StatCan, Luminosité  |  N = nombre de modèles disponibles par cellule")
print("=" * 105)
_aff_pib_3 = ['Annee', 'Mine_Label', 'PIB_N', 'PIB_Moyenne', 'PIB_Mediane',
              'PIB_Ecart_type', 'PIB_CV_pct', 'PIB_Q25', 'PIB_Q75', 'PIB_Min', 'PIB_Max']
print(TABLE_ENSEMBLE_3[_aff_pib_3].to_string(index=False,
      float_format=lambda x: f'{x:,.1f}'))

# Affichage console — % PIB
print("\n" + "=" * 105)
print("  ENSEMBLE 3 MODÈLES PRINCIPAUX — Part du PIB par mine (% du PIB Nunavut)")
print("=" * 105)
_aff_tx_3 = ['Annee', 'Mine_Label', 'TX_N', 'TX_Moyenne', 'TX_Mediane',
             'TX_Ecart_type', 'TX_CV_pct', 'TX_Q25', 'TX_Q75', 'TX_Min', 'TX_Max']
print(TABLE_ENSEMBLE_3[_aff_tx_3].to_string(index=False,
      float_format=lambda x: f'{x:,.2f}'))

# ── 2. Résumé par mine ───────────────────────────────────────────────────────
_TE2_3 = TABLE_ENSEMBLE_3[TABLE_ENSEMBLE_3['PIB_N'] >= 2].copy()

TABLE_RESUME_MINE_3 = (
    _TE2_3.groupby('Mine_Label')
    [['PIB_N',
      'PIB_Moyenne', 'PIB_Mediane', 'PIB_Ecart_type', 'PIB_CV_pct', 'PIB_Q25', 'PIB_Q75',
      'TX_Moyenne',  'TX_Mediane',  'TX_Ecart_type',  'TX_CV_pct',  'TX_Q25',  'TX_Q75']]
    .mean().round(2).reset_index()
)
# Ordre conventionnel des lignes (5 mines, Goose en dernier) au lieu de
# l'ordre alphabétique du groupby
TABLE_RESUME_MINE_3 = (
    TABLE_RESUME_MINE_3.set_index('Mine_Label')
    .reindex([m for m in _MINES_AGG
              if m in TABLE_RESUME_MINE_3['Mine_Label'].values])
    .reset_index()
)

print("\n" + "=" * 95)
_fen_res_3 = (str(int(_TE2_3['Annee'].min())) + '-'
              + str(int(_TE2_3['Annee'].max())))
print("  ENSEMBLE 3 MODÈLES — RÉSUMÉ PAR MINE (M$ CAD 2017, moyenne "
      + _fen_res_3 + ", N >= 2)")
print("=" * 95)
_cols_resume_pib_3 = ['Mine_Label', 'PIB_N', 'PIB_Moyenne', 'PIB_Mediane',
                      'PIB_Ecart_type', 'PIB_CV_pct', 'PIB_Q25', 'PIB_Q75']
print(TABLE_RESUME_MINE_3[_cols_resume_pib_3].to_string(
    index=False, float_format=lambda x: f'{x:,.2f}'))

print("\n" + "=" * 95)
print("  ENSEMBLE 3 MODÈLES — RÉSUMÉ PAR MINE (% du PIB Nunavut, moyenne "
      + _fen_res_3 + ")")
print("=" * 95)
_cols_resume_tx_3 = ['Mine_Label', 'PIB_N', 'TX_Moyenne', 'TX_Mediane',
                     'TX_Ecart_type', 'TX_CV_pct', 'TX_Q25', 'TX_Q75']
print(TABLE_RESUME_MINE_3[_cols_resume_tx_3].to_string(
    index=False, float_format=lambda x: f'{x:,.2f}'))

# ── 2 bis-3mod. Calcul TOTAL 5 mines (avant Excel et LaTeX 3-mod) ──────────
# NB : _MINES_AGG (défini dans la section de l'ensemble élargi) doit contenir
#      les 5 mines, Goose incluse, pour que le Total l'intègre.
_BASE_AGG_3 = _TC2005_3[_TC2005_3['Mine_Label'].isin(_MINES_AGG)]

_TOT_PIB_3 = _BASE_AGG_3.groupby('Annee')[_COLS_PIB_3].sum(min_count=1).reset_index()
_TOT_TX_3  = _BASE_AGG_3.groupby('Annee')[_COLS_TX_3 ].sum(min_count=1).reset_index()

_tot_rows_pib_3, _tot_rows_tx_3 = [], []
for _, _r in _TOT_PIB_3.iterrows():
    _s = _ens_stats(_r[_COLS_PIB_3].values, 'PIB_')
    _s['Annee'] = int(_r['Annee']); _tot_rows_pib_3.append(_s)
for _, _r in _TOT_TX_3.iterrows():
    _s = _ens_stats(_r[_COLS_TX_3].values, 'TX_')
    _s['Annee'] = int(_r['Annee']); _tot_rows_tx_3.append(_s)

ENSEMBLE_TOTAL_3 = (
    pd.DataFrame(_tot_rows_pib_3)
    .merge(pd.DataFrame(_tot_rows_tx_3), on='Annee')
    .sort_values('Annee').reset_index(drop=True)
)
_TOT_BY_YEAR_3 = ENSEMBLE_TOTAL_3.set_index('Annee')

# Stats pluriannuelles du Total 5 mines (3 modèles)
_ENS_TOT_VALIDES_3 = ENSEMBLE_TOTAL_3[ENSEMBLE_TOTAL_3['PIB_N'] >= 2]
_TOTAL_RES_3 = {
    _k: _ENS_TOT_VALIDES_3[_k].mean()
    for _k in ['PIB_N', 'PIB_Moyenne', 'PIB_Mediane', 'PIB_Ecart_type',
               'PIB_CV_pct', 'PIB_Q25', 'PIB_Q75',
               'TX_Moyenne', 'TX_Mediane', 'TX_Ecart_type',
               'TX_CV_pct', 'TX_Q25', 'TX_Q75']
}

# ── 3. Export Excel ──────────────────────────────────────────────────────────
_path_ens_xl_3 = os.path.join(tab_dir, "tableau_ensemble_incertitude_3mod.xlsx")

with pd.ExcelWriter(_path_ens_xl_3, engine='openpyxl') as _xl:
    # Feuille longue + lignes Total 5 mines
    _tot_long_3 = ENSEMBLE_TOTAL_3.copy()
    _tot_long_3.insert(0, 'Mine',       'Total_5_mines')
    _tot_long_3.insert(1, 'Mine_Label', 'Total 5 mines')
    _ens_long_3_aug = pd.concat([TABLE_ENSEMBLE_3, _tot_long_3],
                                ignore_index=True, sort=False)
    _ens_long_3_aug.to_excel(_xl, sheet_name='Ensemble_Long', index=False)

    # Pivots M$ + colonne Total
    for _stat, _lbl in [('PIB_Moyenne', 'Moyenne_M$'),
                        ('PIB_Mediane', 'Mediane_M$'),
                        ('PIB_CV_pct',  'CV_pct_M$'),
                        ('PIB_IQR',     'IQR_M$')]:
        _piv = _TE2_3.pivot_table(index='Annee', columns='Mine_Label',
                                  values=_stat, aggfunc='mean').round(2)
        _piv = _piv.reindex(columns=[m for m in _MINES_AGG if m in _piv.columns])
        _piv['Total 5 mines'] = _TOT_BY_YEAR_3[_stat].round(2)
        _piv.to_excel(_xl, sheet_name=_lbl)

    # Pivots % + colonne Total
    for _stat, _lbl in [('TX_Moyenne', 'Moyenne_Pct'),
                        ('TX_Mediane', 'Mediane_Pct'),
                        ('TX_CV_pct',  'CV_pct_Pct'),
                        ('TX_IQR',     'IQR_Pct'),
                        ('TX_Q25',     'Q25_Pct'),
                        ('TX_Q75',     'Q75_Pct')]:
        _piv = _TE2_3.pivot_table(index='Annee', columns='Mine_Label',
                                  values=_stat, aggfunc='mean').round(2)
        _piv = _piv.reindex(columns=[m for m in _MINES_AGG if m in _piv.columns])
        _piv['Total 5 mines'] = _TOT_BY_YEAR_3[_stat].round(2)
        _piv.to_excel(_xl, sheet_name=_lbl)

    # Résumé par mine + ligne Total 5 mines
    _tot_resume_row_3 = pd.DataFrame([{
        'Mine_Label': 'Total 5 mines',
        **{_k: _v for _k, _v in _TOTAL_RES_3.items()}
    }])
    _resume_aug_3 = pd.concat(
        [TABLE_RESUME_MINE_3, _tot_resume_row_3],
        ignore_index=True, sort=False
    )
    _resume_aug_3.to_excel(_xl, sheet_name='Resume_par_mine', index=False)

    # N modèles + colonne Total
    _piv_n_3 = TABLE_ENSEMBLE_3.pivot_table(index='Annee', columns='Mine_Label',
                                            values='PIB_N', aggfunc='mean').round(0)
    _piv_n_3 = _piv_n_3.reindex(columns=[m for m in _MINES_AGG if m in _piv_n_3.columns])
    _piv_n_3['Total 5 mines'] = _TOT_BY_YEAR_3['PIB_N'].round(0)
    _piv_n_3.to_excel(_xl, sheet_name='N_modeles')

    # NOUVELLE FEUILLE — totaux annuels 5 mines (3 modèles principaux)
    ENSEMBLE_TOTAL_3.round(2).to_excel(
        _xl, sheet_name='Total_5_mines_annuel', index=False
    )

print(f"\n  ✔ Excel 3-modèles exporté : {_path_ens_xl_3}")

# ── 4. LaTeX — tableau d'ensemble par année (2 fichiers : M$ et %) ──────────
_path_ens_tex_3_msc = os.path.join(tab_dir, "tableau_ensemble_incertitude_3mod_valeurs.tex")
_path_ens_tex_3_pct = os.path.join(tab_dir, "tableau_ensemble_incertitude_3mod_parts.tex")
_mines_ord_3 = [m for m in ['Meadowbank', 'Meliadine', 'Hope Bay', 'Baffinland', 'Goose']
                if m in _TE2_3['Mine_Label'].unique()]
_annees_3 = sorted(_TE2_3['Annee'].unique().astype(int))

# ENSEMBLE_TOTAL_3 est déjà calculé plus haut (section 3 Export Excel)
# avant les exports Excel et LaTeX qui l'utilisent.

# Fichier 1 : M$ CAD 2017
with open(_path_ens_tex_3_msc, 'w', encoding='utf-8') as _f:
    _write_ens_table_latex(
        _f, _TE2_3, _mines_ord_3, _annees_3,
        col_med='PIB_Mediane', col_q25='PIB_Q25', col_q75='PIB_Q75', col_cv='PIB_CV_pct',
        caption="Statistiques d'ensemble du PIB par mine --- Nunavut "
                "(M\\$ CAD, base 2017, 3 modèles principaux)",
        label="tab:ensemble_pib_msca_3mod",
        fmt_med=lambda v: _fmt_fr(v, 0),
        fmt_ic =lambda v: _fmt_fr(v, 0),
        fmt_cv =lambda v: _fmt_fr(v, 1),
        total_df=ENSEMBLE_TOTAL_3,
        tot_col_med='PIB_Mediane', tot_col_cv='PIB_CV_pct',
        tot_col_q25='PIB_Q25', tot_col_q75='PIB_Q75',
        tot_col_n='PIB_N',
        compact=True
    )
print(f"  ✔ LaTeX 3-modèles (M$) exporté : {_path_ens_tex_3_msc}")

# Fichier 2 : % du PIB Nunavut
with open(_path_ens_tex_3_pct, 'w', encoding='utf-8') as _f:
    _write_ens_table_latex(
        _f, _TE2_3, _mines_ord_3, _annees_3,
        col_med='TX_Mediane', col_q25='TX_Q25', col_q75='TX_Q75', col_cv='TX_CV_pct',
        caption="Statistiques d'ensemble de la part du PIB par mine --- Nunavut "
                "(\\% du PIB territorial, 3 modèles principaux)",
        label="tab:ensemble_pib_pct_3mod",
        fmt_med=lambda v: _fmt_fr(v, 1),
        fmt_ic =lambda v: _fmt_fr(v, 1),
        fmt_cv =lambda v: _fmt_fr(v, 1),
        total_df=ENSEMBLE_TOTAL_3,
        tot_col_med='TX_Mediane', tot_col_cv='TX_CV_pct',
        tot_col_q25='TX_Q25', tot_col_q75='TX_Q75',
        tot_col_n='TX_N',
        compact=True,
        note_renvoi="tab:ensemble_pib_msca_3mod"   # colonne Total définie au tableau en M$
    )
print(f"  ✔ LaTeX 3-modèles (%) exporté : {_path_ens_tex_3_pct}")

# ── 5. LaTeX — résumé par mine ──────────────────────────────────────────────
_path_res_tex_3 = os.path.join(tab_dir, "tableau_resume_ensemble_mine_3mod.tex")
# Notes des deux tableaux du fichier : le tableau en M$ définit les statistiques, le
# tableau en % y renvoie (la fenêtre des moyennes reste dans les titres)
_note_mod_3 = ("Statistiques calculées chaque année entre les modèles Emploi, StatCan et "
               "Luminosité, puis moyennées sur la période (section~\\ref{subsec:agregation}). "
               "CV moyen : moyenne des CV annuels ; il ne se déduit pas des colonnes "
               "Moyenne et Écart-type moyen. Total 5 mines : statistiques calculées sur la "
               "somme des cinq mines, identique d'un modèle à l'autre.")
_note_mod_3_pct = ("Mêmes statistiques qu'au tableau~\\ref{tab:resume_ensemble_mine_msc_3mod}, "
                   "calculées sur les parts du PIB territorial ; CV moyen : moyenne des CV annuels.")
# Colonne N_moy : affichée seulement si le nombre de modèles varie ; elle est alors définie dans la note
_n_cols_3 = pd.concat([TABLE_RESUME_MINE_3['PIB_N'], pd.Series([_TOTAL_RES_3['PIB_N']])])
_aff_n_3 = _n_cols_3.round(6).nunique() > 1
if _aff_n_3:
    _note_mod_3 += " $N_{\\text{moy}}$ : nombre moyen de modèles disponibles par année."
_col_n_3 = (lambda v: f" & {_fmt_fr(v, 1)}") if _aff_n_3 else (lambda v: "")
_tab_3 = "lrrrrrrr" if _aff_n_3 else "lrrrrrr"
_ent_n_3 = " & $N_{\\text{moy}}$" if _aff_n_3 else ""
_fen_leg_3 = _fen_res_3.replace('-', '--')

# _TOTAL_RES_3 est déjà calculé plus haut (section 2 bis-3mod) avant l'Excel.

with open(_path_res_tex_3, 'w', encoding='utf-8') as _f:
    # Table A — M$
    _f.write("\\begin{table}[htbp]\n\\centering\n")
    _f.write("\\caption{Statistiques descriptives des estimations du PIB par mine "
             "--- Nunavut (M\\$ CAD de 2017, moyennes " + _fen_leg_3 + ") "
             "--- ensemble des 3 modèles principaux}\n")
    _f.write("\\label{tab:resume_ensemble_mine_msc_3mod}\n")
    _f.write("\\begin{tabular}{" + _tab_3 + "}\n\\hline\\hline\n")
    _f.write("Mine" + _ent_n_3 + " & Moyenne & Médiane & "
             "Écart-type moyen & CV moyen (\\%) & Q25 & Q75 \\\\\n")
    _f.write("\\hline\n")
    for _, _r in TABLE_RESUME_MINE_3.iterrows():
        _f.write(
            f"{_r['Mine_Label']}{_col_n_3(_r['PIB_N'])} & "
            f"{_fmt_fr(_r['PIB_Moyenne'], 1)} & {_fmt_fr(_r['PIB_Mediane'], 1)} & "
            f"{_fmt_fr(_r['PIB_Ecart_type'], 1)} & {_fmt_fr(_r['PIB_CV_pct'], 1)} & "
            f"{_fmt_fr(_r['PIB_Q25'], 1)} & {_fmt_fr(_r['PIB_Q75'], 1)} \\\\\n"
        )
    # Ligne Total 5 mines
    _f.write("\\hline\n")
    _f.write(
        f"\\textbf{{Total 5 mines}}{_col_n_3(_TOTAL_RES_3['PIB_N'])} & "
        f"{_fmt_fr(_TOTAL_RES_3['PIB_Moyenne'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES_3['PIB_Mediane'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES_3['PIB_Ecart_type'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES_3['PIB_CV_pct'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES_3['PIB_Q25'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES_3['PIB_Q75'], 1)} \\\\\n"
    )
    _f.write("\\hline\\hline\n")
    _f.write("\\end{tabular}\n\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize "
             "\\textit{Note :} " + _note_mod_3 + "\n\\end{minipage}\n\\end{table}\n\n")

    # Table B — % PIB
    _f.write("\\begin{table}[htbp]\n\\centering\n")
    _f.write("\\caption{Statistiques descriptives de la part du PIB par mine "
             "--- Nunavut (\\% du PIB territorial, moyennes " + _fen_leg_3 + ") "
             "--- ensemble des 3 modèles principaux}\n")
    _f.write("\\label{tab:resume_ensemble_mine_pct_3mod}\n")
    _f.write("\\begin{tabular}{" + _tab_3 + "}\n\\hline\\hline\n")
    _f.write("Mine" + _ent_n_3 + " & Moyenne & Médiane & "
             "Écart-type moyen & CV moyen (\\%) & Q25 & Q75 \\\\\n")
    _f.write("\\hline\n")
    for _, _r in TABLE_RESUME_MINE_3.iterrows():
        _f.write(
            f"{_r['Mine_Label']}{_col_n_3(_r['PIB_N'])} & "
            f"{_fmt_fr(_r['TX_Moyenne'], 2)} & {_fmt_fr(_r['TX_Mediane'], 2)} & "
            f"{_fmt_fr(_r['TX_Ecart_type'], 2)} & {_fmt_fr(_r['TX_CV_pct'], 1)} & "
            f"{_fmt_fr(_r['TX_Q25'], 2)} & {_fmt_fr(_r['TX_Q75'], 2)} \\\\\n"
        )
    # Ligne Total 5 mines
    _f.write("\\hline\n")
    _f.write(
        f"\\textbf{{Total 5 mines}}{_col_n_3(_TOTAL_RES_3['PIB_N'])} & "
        f"{_fmt_fr(_TOTAL_RES_3['TX_Moyenne'], 2)} & "
        f"{_fmt_fr(_TOTAL_RES_3['TX_Mediane'], 2)} & "
        f"{_fmt_fr(_TOTAL_RES_3['TX_Ecart_type'], 2)} & "
        f"{_fmt_fr(_TOTAL_RES_3['TX_CV_pct'], 1)} & "
        f"{_fmt_fr(_TOTAL_RES_3['TX_Q25'], 2)} & "
        f"{_fmt_fr(_TOTAL_RES_3['TX_Q75'], 2)} \\\\\n"
    )
    _f.write("\\hline\\hline\n")
    _f.write("\\end{tabular}\n\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize "
             "\\textit{Note :} " + _note_mod_3_pct + "\n\\end{minipage}\n\\end{table}\n")
print(f"  ✔ LaTeX résumé par mine 3-modèles exporté : {_path_res_tex_3}")

# ── 6. Fan charts (3 modèles) ───────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        12,
    'axes.titlesize':   13,
    'axes.labelsize':   12,
    'xtick.labelsize':  11,
    'ytick.labelsize':  11,
    'axes.linewidth':   0.8,
    'axes.edgecolor':   '#333333',
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'grid.color':       '#CCCCCC',
    'grid.linewidth':   0.6,
})

_mines_fan_3 = [m for m in ['Meadowbank', 'Meliadine', 'Hope Bay', 'Baffinland', 'Goose']
                if m in TABLE_ENSEMBLE_3['Mine_Label'].unique()]
_col_pib_mod_3 = dict(zip(_NOMS_MOD_3, _COLS_PIB_3))

fig_fan_3, axes_fan_3 = plt.subplots(3, 2, figsize=(16, 16), facecolor='white')
#fig_fan_3.suptitle(
#    "Estimations du PIB par mine — Nunavut (M\\$ CAD, base 2017)\n"
#    "Ensemble 3 modèles principaux : Emploi, StatCan, Luminosité",
#    fontsize=14, fontweight='bold', y=1.01, fontfamily='serif'
#)

for _ax, _mine in zip(axes_fan_3.flatten(), _mines_fan_3):
    _c  = _C_MINE.get(_mine, '#444444')
    _dm = TABLE_ENSEMBLE_3[TABLE_ENSEMBLE_3['Mine_Label'] == _mine].sort_values('Annee')
    _dm = _dm[_dm['PIB_N'] >= 1].reset_index(drop=True)

    if _dm.empty:
        _ax.set_visible(False); continue

    _ann = _dm['Annee'].values.astype(int)

    _ax.fill_between(_ann, _dm['PIB_Min'], _dm['PIB_Max'],
                     color=_c, alpha=0.12, label='[Min ; Max]', zorder=2)
    _ax.fill_between(_ann,
                     _dm['PIB_Q25'].where(_dm['PIB_N'] >= 2),
                     _dm['PIB_Q75'].where(_dm['PIB_N'] >= 2),
                     color=_c, alpha=0.28,
                     label='IC$_{50}$ [Q25 ; Q75]', zorder=3)
    _mask_med = _dm['PIB_N'] >= 1
    _ax.plot(_ann[_mask_med], _dm.loc[_mask_med, 'PIB_Mediane'],
             color=_c, linewidth=2.4, linestyle='-', zorder=5,
             marker='o', markersize=5, markeredgecolor='white', markeredgewidth=0.5,
             label='Médiane')
    _mask_moy = _dm['PIB_N'] >= 2
    _ax.plot(_ann[_mask_moy], _dm.loc[_mask_moy, 'PIB_Moyenne'],
             color=_c, linewidth=1.6, linestyle='--', zorder=4, alpha=0.85,
             label='Moyenne')

    for _nom_m, _col_m in _col_pib_mod_3.items():
        _dm_mod = TABLE_ENSEMBLE_3[
            (TABLE_ENSEMBLE_3['Mine_Label'] == _mine) &
            TABLE_ENSEMBLE_3[_col_m].notna()
        ].sort_values('Annee')
        if _dm_mod.empty: continue
        _ax.scatter(
            _dm_mod['Annee'], _dm_mod[_col_m],
            color=_C_MOD.get(_nom_m, '#888888'),
            s=36, alpha=0.85, zorder=6,
            marker='D', linewidths=0.4, edgecolors='white',
            label=_nom_m
        )

    _ax.set_title(_mine, fontsize=12, fontweight='bold',
                  color=_c, pad=6, fontfamily='serif')
    _ax.set_xlabel('Année', fontsize=12, labelpad=5)
    _ax.set_ylabel('PIB estimé (M\\$ CAD, base 2017)', fontsize=12, labelpad=5)
    _ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
    _ax.set_ylim(bottom=0)
    _ax.xaxis.set_major_locator(mticker.MultipleLocator(3))
    _ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
    _ax.tick_params(axis='x', labelrotation=45)
    _ax.spines['top'].set_visible(False)
    _ax.spines['right'].set_visible(False)
    _ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
    _ax.set_axisbelow(True)
    _ax.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC',
               ncol=2, loc='upper left', borderpad=0.5, handlelength=1.4)

# Masquer les axes inutilisés de la grille 3×2 (6e case avec 5 mines)
for _ax in axes_fan_3.flatten()[len(_mines_fan_3):]:
    _ax.axis('off')

plt.tight_layout(h_pad=3.5, w_pad=3.0)
_fp_fan_3 = os.path.join(fig_dir, "fan_chart_PIB_ensemble_mines_3mod.png")
plt.savefig(_fp_fan_3, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Fan chart 3-modèles exporté : {_fp_fan_3}")

# ── 6 bis. Fan charts en % du PIB (3 modèles) ───────────────────────────────
_col_tx_mod_3 = dict(zip(_NOMS_MOD_3, _COLS_TX_3))

fig_fan_3p, axes_fan_3p = plt.subplots(3, 2, figsize=(16, 16), facecolor='white')
#fig_fan_3p.suptitle(
#    "Part du PIB par mine — Nunavut (\\% du PIB territorial)\n"
#    "Ensemble 3 modèles principaux : Emploi, StatCan, Luminosité",
#    fontsize=14, fontweight='bold', y=1.01, fontfamily='serif'
#)

for _ax, _mine in zip(axes_fan_3p.flatten(), _mines_fan_3):
    _c  = _C_MINE.get(_mine, '#444444')
    _dm = TABLE_ENSEMBLE_3[TABLE_ENSEMBLE_3['Mine_Label'] == _mine].sort_values('Annee')
    _dm = _dm[_dm['TX_N'] >= 1].reset_index(drop=True)

    if _dm.empty:
        _ax.set_visible(False); continue

    _ann = _dm['Annee'].values.astype(int)

    _ax.fill_between(_ann, _dm['TX_Min'], _dm['TX_Max'],
                     color=_c, alpha=0.12, label='[Min ; Max]', zorder=2)
    _ax.fill_between(_ann,
                     _dm['TX_Q25'].where(_dm['TX_N'] >= 2),
                     _dm['TX_Q75'].where(_dm['TX_N'] >= 2),
                     color=_c, alpha=0.28,
                     label='IC$_{50}$ [Q25 ; Q75]', zorder=3)
    _mask_med = _dm['TX_N'] >= 1
    _ax.plot(_ann[_mask_med], _dm.loc[_mask_med, 'TX_Mediane'],
             color=_c, linewidth=2.4, linestyle='-', zorder=5,
             marker='o', markersize=5, markeredgecolor='white', markeredgewidth=0.5,
             label='Médiane')
    _mask_moy = _dm['TX_N'] >= 2
    _ax.plot(_ann[_mask_moy], _dm.loc[_mask_moy, 'TX_Moyenne'],
             color=_c, linewidth=1.6, linestyle='--', zorder=4, alpha=0.85,
             label='Moyenne')

    for _nom_m, _col_m in _col_tx_mod_3.items():
        _dm_mod = TABLE_ENSEMBLE_3[
            (TABLE_ENSEMBLE_3['Mine_Label'] == _mine) &
            TABLE_ENSEMBLE_3[_col_m].notna()
        ].sort_values('Annee')
        if _dm_mod.empty: continue
        _ax.scatter(
            _dm_mod['Annee'], _dm_mod[_col_m],
            color=_C_MOD.get(_nom_m, '#888888'),
            s=36, alpha=0.85, zorder=6,
            marker='D', linewidths=0.4, edgecolors='white',
            label=_nom_m
        )

    _ax.set_title(_mine, fontsize=12, fontweight='bold',
                  color=_c, pad=6, fontfamily='serif')
    _ax.set_xlabel('Année', fontsize=12, labelpad=5)
    _ax.set_ylabel('Part du PIB du Nunavut (%)', fontsize=12, labelpad=5)
    # Nombre de décimales adapté à l'échelle de chaque panneau (Goose : pas de 0,25)
    _ax.yaxis.set_major_formatter(_PourcentFr(xmax=100))
    _ax.set_ylim(bottom=0)
    _ax.xaxis.set_major_locator(mticker.MultipleLocator(3))
    _ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
    _ax.tick_params(axis='x', labelrotation=45)
    _ax.spines['top'].set_visible(False)
    _ax.spines['right'].set_visible(False)
    _ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
    _ax.set_axisbelow(True)
    _ax.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC',
               ncol=2, loc='best', borderpad=0.5, handlelength=1.4)

# Masquer les axes inutilisés de la grille 3×2 (6e case avec 5 mines)
for _ax in axes_fan_3p.flatten()[len(_mines_fan_3):]:
    _ax.axis('off')

plt.tight_layout(h_pad=3.5, w_pad=3.0)
_fp_fan_3p = os.path.join(fig_dir, "fan_chart_PIB_ensemble_mines_3mod_pct.png")
plt.savefig(_fp_fan_3p, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Fan chart 3-modèles (% PIB) exporté : {_fp_fan_3p}")

# ── 7. Carte thermique CV (3 modèles) ───────────────────────────────────────
_piv_cv_heat_3 = TABLE_ENSEMBLE_3.pivot_table(
    index='Mine_Label', columns='Annee',
    values='PIB_CV_pct', aggfunc='mean'
).reindex(index=_mines_fan_3)
_mines_heat_3 = [m for m in _mines_fan_3 if m in _piv_cv_heat_3.index]
_piv_cv_heat_3 = _piv_cv_heat_3.reindex(index=_mines_heat_3)
# Colonnes alignées sur celles du pivot des CV : pivot_table y supprime les
# années où le CV est NaN partout (2005-2008), alors que PIB_N y vaut 0 ;
# lus par position, les N étaient décalés de quatre ans.
_piv_n_heat_3 = TABLE_ENSEMBLE_3.pivot_table(
    index='Mine_Label', columns='Annee',
    values='PIB_N', aggfunc='mean'
).reindex(index=_mines_heat_3, columns=_piv_cv_heat_3.columns)

fig_heat_3, ax_heat_3 = plt.subplots(
    figsize=(max(12, len(_piv_cv_heat_3.columns) * 0.65), 5.5),
    facecolor='white'
)
_cv_vals_3 = _piv_cv_heat_3.values.astype(float)
_vmax_3    = np.nanpercentile(_cv_vals_3, 95) if not np.all(np.isnan(_cv_vals_3)) else 50

_im_3 = ax_heat_3.imshow(
    _cv_vals_3, aspect='auto', cmap='RdYlGn_r',
    vmin=0, vmax=max(_vmax_3, 50), interpolation='nearest'
)

_n_rows_3, _n_cols_3 = _cv_vals_3.shape
for _r in range(_n_rows_3):
    for _cl in range(_n_cols_3):
        _val_cv = _cv_vals_3[_r, _cl]
        _val_n  = _piv_n_heat_3.values[_r, _cl] if not _piv_n_heat_3.empty else np.nan
        if np.isnan(_val_cv):
            _txt = '—'; _col_txt = '#595959'
        else:
            _txt = f'{_fr(_val_cv)} %\n(N={int(_val_n)})'
            _col_txt = _couleur_texte(_im_3.cmap(_im_3.norm(_val_cv)))
        ax_heat_3.text(_cl, _r, _txt, ha='center', va='center',
                       fontsize=7.5, color=_col_txt, fontfamily='serif')

ax_heat_3.set_xticks(range(_n_cols_3))
ax_heat_3.set_xticklabels([str(int(c)) for c in _piv_cv_heat_3.columns],
                          rotation=55, ha='right', fontsize=9)
ax_heat_3.set_yticks(range(_n_rows_3))
ax_heat_3.set_yticklabels(_mines_heat_3, fontsize=10, fontfamily='serif')
_cbar_3 = plt.colorbar(_im_3, ax=ax_heat_3, pad=0.015, fraction=0.025)
_cbar_3.set_label("Coefficient de variation (%)", fontsize=10, fontfamily='serif')
_cbar_3.ax.tick_params(labelsize=9)
ax_heat_3.set_title(
#    "Incertitude inter-modèles — Ensemble 3 modèles principaux (Emploi, StatCan, Luminosité)\n"
    "Vert : fort consensus  |  Rouge : forte divergence  |  N : nombre de modèles disponibles",
    fontsize=12, fontweight='bold', pad=8, fontfamily='serif'
)
ax_heat_3.set_xlabel('Année', fontsize=12, labelpad=6)
plt.tight_layout()
_fp_heat_3 = os.path.join(fig_dir, "heatmap_CV_incertitude_modeles_3mod.png")
plt.savefig(_fp_heat_3, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Carte thermique 3-modèles exportée : {_fp_heat_3}")

# ── 8. Graphique consensus (3 modèles) ──────────────────────────────────────
_TE3_3 = TABLE_ENSEMBLE_3[
    (TABLE_ENSEMBLE_3['PIB_N'] >= 2) &
    (TABLE_ENSEMBLE_3['Mine_Label'].isin(_mines_fan_3))
].copy()

_agg_tot_3 = (
    _TE3_3.groupby('Annee')
    .agg(
        PIB_Mediane_tot = ('PIB_Mediane', 'sum'),
        PIB_Q25_tot     = ('PIB_Q25',     'sum'),
        PIB_Q75_tot     = ('PIB_Q75',     'sum'),
        PIB_CV_moy      = ('PIB_CV_pct',  'mean'),
        N_mines         = ('Mine_Label',  'count'),
    ).reset_index().sort_values('Annee')
)

fig_rec_3, (ax_rec_3, ax_cv_3) = plt.subplots(
    2, 1, figsize=(14, 9), facecolor='white',
    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.35}
)

_annees_rec_3 = sorted(_TE3_3['Annee'].unique().astype(int))
_x_rec_3      = np.arange(len(_annees_rec_3))
_bottom_3     = np.zeros(len(_annees_rec_3))

for _mine in _mines_fan_3:
    _dm_r = (_TE3_3[_TE3_3['Mine_Label'] == _mine]
             .set_index('Annee').reindex(_annees_rec_3))
    _vals  = _dm_r['PIB_Mediane'].fillna(0).values
    _err_lo = (_dm_r['PIB_Mediane'] - _dm_r['PIB_Q25']).fillna(0).values
    _err_hi = (_dm_r['PIB_Q75']     - _dm_r['PIB_Mediane']).fillna(0).values
    _c_r    = _C_MINE.get(_mine, '#888888')
    ax_rec_3.bar(_x_rec_3, _vals, bottom=_bottom_3,
                 color=_c_r, alpha=0.82, edgecolor='white', linewidth=0.3,
                 width=0.70, zorder=3, label=_mine)
    ax_rec_3.errorbar(_x_rec_3, _bottom_3 + _vals,
                      yerr=[_err_lo, _err_hi], fmt='none', ecolor=_c_r,
                      elinewidth=1.2, capsize=3, capthick=1.0, alpha=0.70, zorder=4)
    _bottom_3 = _bottom_3 + _vals

# Total 5 mines = médiane inter-modèles du total (ENSEMBLE_TOTAL_3), soit la
# colonne « Total » des tableaux d'ensemble. Les trois modèles répartissant le
# même agrégat, elle est égale à l'agrégat officiel VAOA + VAF + SAMP. Le sommet
# des barres (somme des médianes par mine) s'en écarte : la médiane n'est pas
# additive.
ax_rec_3.plot(_x_rec_3,
              _TOT_BY_YEAR_3.reindex(_annees_rec_3)['PIB_Mediane'].values,
              color='#222222', linewidth=1.8, linestyle='--',
              marker='D', markersize=4.5, markeredgecolor='white', markeredgewidth=0.5,
              zorder=5, label='Total 5 mines (agrégat officiel réparti)')

ax_rec_3.set_xticks(_x_rec_3)
ax_rec_3.set_xticklabels([str(a) for a in _annees_rec_3], rotation=50, ha='right')
ax_rec_3.set_xlim(-0.55, len(_annees_rec_3) - 0.45)
ax_rec_3.set_ylim(bottom=0)
ax_rec_3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
ax_rec_3.set_ylabel('PIB estimé — médiane (M\\$ CAD, base 2017)', fontsize=12, labelpad=5)
ax_rec_3.set_title(
#    "Estimation consensus du PIB par mine — Nunavut (Ensemble 3 modèles principaux)\n"
    "Médiane inter-modèles + barres d’erreur [Q25 ; Q75]",
    fontsize=13, fontweight='bold', pad=8, fontfamily='serif'
)
ax_rec_3.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC', ncol=3, loc='upper left')
ax_rec_3.spines['top'].set_visible(False)
ax_rec_3.spines['right'].set_visible(False)
ax_rec_3.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
ax_rec_3.set_axisbelow(True)

_cv_rec_3 = _agg_tot_3.set_index('Annee').reindex(_annees_rec_3)['PIB_CV_moy'].values
_colors_cv_3 = ['#27AE60' if v < 20 else ('#F39C12' if v < 40 else '#C0392B')
                for v in np.nan_to_num(_cv_rec_3, nan=0)]
ax_cv_3.bar(_x_rec_3, _cv_rec_3, color=_colors_cv_3, alpha=0.82,
            edgecolor='white', linewidth=0.3, width=0.70, zorder=3)
ax_cv_3.axhline(20, color='#27AE60', linewidth=1.0, linestyle='--', alpha=0.7,
                label='Seuil 20 % (accord fort)')
ax_cv_3.axhline(40, color='#C0392B', linewidth=1.0, linestyle='--', alpha=0.7,
                label='Seuil 40 % (divergence)')
ax_cv_3.set_xticks(_x_rec_3)
ax_cv_3.set_xticklabels([str(a) for a in _annees_rec_3], rotation=50, ha='right')
ax_cv_3.set_xlim(-0.55, len(_annees_rec_3) - 0.45)
ax_cv_3.set_ylim(bottom=0)
ax_cv_3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v) + ' %'))
ax_cv_3.set_ylabel('CV moyen (%)', fontsize=12, labelpad=5)
ax_cv_3.set_title('Incertitude inter-modèles (CV moyen)', fontsize=11)
ax_cv_3.legend(fontsize=10, framealpha=0.92, edgecolor='#CCCCCC', loc='upper right')
ax_cv_3.spines['top'].set_visible(False)
ax_cv_3.spines['right'].set_visible(False)
ax_cv_3.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#CCCCCC', zorder=0)
ax_cv_3.set_axisbelow(True)

plt.tight_layout()
_fp_rec_3 = os.path.join(fig_dir, "fig_consensus_PIB_mines_ensemble_3mod.png")
plt.savefig(_fp_rec_3, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Graphique consensus 3-modèles exporté : {_fp_rec_3}")

# ── 9. Récapitulatif console (3 modèles) ────────────────────────────────────
print("\n" + "=" * 80)
print("  ANALYSE D'INCERTITUDE — ENSEMBLE 3 MODÈLES PRINCIPAUX — FICHIERS GÉNÉRÉS")
print("=" * 80)
print(f"  Excel  : {_path_ens_xl_3}")
print(f"  LaTeX  : {_path_ens_tex_3_msc}")
print(f"  LaTeX  : {_path_ens_tex_3_pct}")
print(f"  LaTeX  : {_path_res_tex_3}")
print(f"  Figure : {_fp_fan_3}")
print(f"  Figure : {_fp_heat_3}")
print(f"  Figure : {_fp_rec_3}")
print("=" * 80)
print(f"  • Modèles inclus : {', '.join(_NOMS_MOD_3)}")
print(f"  • CV moyen (toutes mines, toutes années) : "
      f"{TABLE_ENSEMBLE_3['PIB_CV_pct'].mean():.1f}%")
_best_agree_3 = TABLE_ENSEMBLE_3.dropna(subset=['PIB_CV_pct']).loc[
    TABLE_ENSEMBLE_3.dropna(subset=['PIB_CV_pct'])['PIB_CV_pct'].idxmin()
]
print(f"  • Meilleur accord : {_best_agree_3['Mine_Label']} "
      f"en {int(_best_agree_3['Annee'])} "
      f"(CV = {_best_agree_3['PIB_CV_pct']:.1f}%)")
_worst_agree_3 = TABLE_ENSEMBLE_3.dropna(subset=['PIB_CV_pct']).loc[
    TABLE_ENSEMBLE_3.dropna(subset=['PIB_CV_pct'])['PIB_CV_pct'].idxmax()
]
print(f"  • Plus forte divergence : {_worst_agree_3['Mine_Label']} "
      f"en {int(_worst_agree_3['Annee'])} "
      f"(CV = {_worst_agree_3['PIB_CV_pct']:.1f}%)")
print("=" * 80)
plt.rcdefaults()
plt.show()


#%% VALIDATION EXTERNE — COMPARAISON DES MODÈLES À STATISTIQUE CANADA
################################################################################
# SOUS-SECTION : VALIDATION EXTERNE CONTRE LE BENCHMARK STATISTIQUE CANADA
#
# Justification méthodologique :
#   Statistique Canada (PIB_SC) fournit une décomposition par mine fondée sur
#   les comptes nationaux (VAF + SAMP allouée). Bien que cette série ne
#   constitue pas une « vérité-terrain » au sens strict (StatCan ne publie
#   pas officiellement de PIB par mine), elle représente la meilleure
#   référence institutionnelle disponible et sert ici de benchmark externe.
#
# Approche : pour chaque modèle X ∈ {Emploi, OLS, Chen, Score, Luminosité},
#   on évalue l'écart à StatCan sur les cellules (Mine × Année) où les deux
#   séries sont simultanément disponibles. On calcule :
#
#     • MAE       : erreur absolue moyenne (M$)
#     • RMSE      : racine de l'erreur quadratique moyenne (M$)
#     • MAPE      : erreur absolue en pourcentage de StatCan (%)
#     • Biais     : erreur moyenne (M$, positif = surestime)
#     • Corr. Pearson  : corrélation linéaire
#     • Corr. Spearman : corrélation de rang
#     • Theil U₂  : ratio RMSE / RMSE_naïf (1 = naïf, <1 = mieux)
#     • n         : nombre de cellules de comparaison
#
# Sortie : tableau Excel + table LaTeX classée + scatter plots vs StatCan +
#          diagrammes de Bland-Altman.
################################################################################

from scipy.stats import pearsonr, spearmanr

# ─────────────────────────────────────────────────────────────────────────────
# 1. Définition des modèles à valider et benchmark
# ─────────────────────────────────────────────────────────────────────────────
_MODELES_VAL = {
    'Emploi':        'PIB_Emploi',
    'OLS (MCO)':     'PIB_OLS',
    'Chen':          'PIB_CHEN',
    'Score pondéré': 'PIB_SCORE',
    'Luminosité':    'PIB_DN',
}
_BENCHMARK = 'PIB_SC'
# Nombre de modèles validés (calculé), en chiffres et en lettres pour les légendes
_n_mod_val = len(_MODELES_VAL)
_n_mod_val_mots = {2: 'deux', 3: 'trois', 4: 'quatre', 5: 'cinq', 6: 'six',
                   7: 'sept', 8: 'huit'}.get(_n_mod_val, str(_n_mod_val))

print("\n" + "=" * 78)
print(f"  VALIDATION EXTERNE — COMPARAISON DES {_n_mod_val} MODÈLES À STATISTIQUE CANADA")
print("=" * 78)

_BASE_VAL = TABLE_COMP[
    (TABLE_COMP['Annee'] >= 2005) & (TABLE_COMP['Annee'] <= 2024)
].copy()

# Échantillon effectivement commun aux modèles validés et à la référence. Il est
# CALCULÉ : la fenêtre des clés par mine a déjà changé deux fois, et les
# légendes qui annonçaient 2005--2024 en dur décrivaient une profondeur que
# les métriques n'ont pas.
_VAL_CELLS = _BASE_VAL[
    ['Annee', 'Mine_Label', _BENCHMARK] + list(_MODELES_VAL.values())
].dropna()
_n_val_cells = int(len(_VAL_CELLS))
_fen_val_cells = (str(int(_VAL_CELLS['Annee'].min())) + '--'
                  + str(int(_VAL_CELLS['Annee'].max())))
# même fenêtre pour toutes les mines : inutile de les énumérer dans le titre
_bornes_val_mine_unique = (_VAL_CELLS.groupby('Mine_Label')['Annee'].agg(['min', 'max'])
                           .drop_duplicates().shape[0] == 1)
_bornes_val_mine = ', '.join(
    str(_lbl) + ' ' + str(int(_g['Annee'].min()))
    + '--' + str(int(_g['Annee'].max()))
    for _lbl, _g in sorted(_VAL_CELLS.groupby('Mine_Label'),
                           key=lambda _t: (int(_t[1]['Annee'].min()), str(_t[0]))))
print("  Échantillon de validation : " + str(_n_val_cells)
      + " cellules (mine x année) communes, " + _fen_val_cells)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Calcul des métriques de validation (global + par mine)
# ─────────────────────────────────────────────────────────────────────────────
def _metrics_vs_sc(y_mod, y_sc, mine=None):
    """Métriques de validation d'un modèle vs StatCan sur cellules communes.

    `mine` (facultatif) : identifiant de mine de chaque ligne. S'il est fourni,
    la prévision naïve du Theil U2 est la valeur StatCan de la MÊME mine à
    l'année précédente ; sans lui, c'est la ligne précédente (séries déjà
    ordonnées dans le temps : une seule mine, ou totaux annuels).

    Utilise sMAPE (symmetric MAPE) au lieu du MAPE classique pour rester
    borné [0, 200] % même quand StatCan ≈ 0 :
        sMAPE = 100 × |mod-sc| / ((|mod|+|sc|)/2)
    """
    _df = pd.DataFrame({'mod': pd.to_numeric(y_mod, errors='coerce'),
                        'sc':  pd.to_numeric(y_sc,  errors='coerce')})
    _df['mine'] = mine.values if mine is not None else 0
    _df = _df.dropna()
    n = len(_df)
    if n < 3:
        return {'n': n, 'MAE': np.nan, 'RMSE': np.nan, 'MAPE': np.nan,
                'Biais': np.nan, 'Pearson': np.nan, 'Spearman': np.nan,
                'Theil_U2': np.nan}
    err = _df['mod'].values - _df['sc'].values
    mae   = float(np.mean(np.abs(err)))
    rmse  = float(np.sqrt(np.mean(err**2)))
    # sMAPE — borné [0, 200] %, robuste aux cellules StatCan ≈ 0
    _denom = (np.abs(_df['mod'].values) + np.abs(_df['sc'].values)) / 2.0
    _denom_safe = np.where(_denom == 0, np.nan, _denom)
    mape  = float(np.nanmean(np.abs(err) / _denom_safe) * 100)
    biais = float(np.mean(err))
    # Corrélations
    try:
        pear = float(pearsonr(_df['mod'], _df['sc'])[0])
    except Exception:
        pear = np.nan
    try:
        spear = float(spearmanr(_df['mod'], _df['sc'])[0])
    except Exception:
        spear = np.nan
    # Theil's U2 : RMSE_modele / RMSE_prevision_naive (sc de la même mine en t-1)
    _d_naif = (_df['sc'] - _df.groupby('mine')['sc'].shift(1)).dropna()
    if len(_d_naif) > 0:
        rmse_naif = float(np.sqrt(np.mean(_d_naif.values**2)))
        u2 = rmse / rmse_naif if rmse_naif > 0 else np.nan
    else:
        u2 = np.nan
    return {'n': n, 'MAE': mae, 'RMSE': rmse, 'MAPE': mape,
            'Biais': biais, 'Pearson': pear, 'Spearman': spear,
            'Theil_U2': u2}

# Global (toutes mines confondues)
_VAL_GLOBAL_ROWS = []
for _nom_m, _col_m in _MODELES_VAL.items():
    _m = _metrics_vs_sc(_BASE_VAL[_col_m], _BASE_VAL[_BENCHMARK],
                        mine=_BASE_VAL['Mine'])
    _m['Modele'] = _nom_m
    _VAL_GLOBAL_ROWS.append(_m)
VALIDATION_GLOBAL = pd.DataFrame(_VAL_GLOBAL_ROWS)[
    ['Modele', 'n', 'MAE', 'RMSE', 'MAPE', 'Biais',
     'Pearson', 'Spearman', 'Theil_U2']
].sort_values('MAPE')

print("\n  --- Métriques de validation externe vs StatCan (toutes mines, 2005–2024) ---")
print(VALIDATION_GLOBAL.to_string(index=False,
                                  float_format=lambda x: f'{x:,.2f}'))

# Par mine
_VAL_MINE_ROWS = []
for _mine in _BASE_VAL['Mine'].dropna().unique():
    _sub = _BASE_VAL[_BASE_VAL['Mine'] == _mine]
    for _nom_m, _col_m in _MODELES_VAL.items():
        _m = _metrics_vs_sc(_sub[_col_m], _sub[_BENCHMARK])
        _m['Mine']   = _mine
        _m['Modele'] = _nom_m
        _VAL_MINE_ROWS.append(_m)
VALIDATION_PAR_MINE = pd.DataFrame(_VAL_MINE_ROWS)[
    ['Mine', 'Modele', 'n', 'MAE', 'RMSE', 'MAPE', 'Biais',
     'Pearson', 'Spearman', 'Theil_U2']
].sort_values(['Mine', 'MAPE'])

print("\n  --- Métriques de validation externe vs StatCan, par mine ---")
print(VALIDATION_PAR_MINE.to_string(index=False,
                                    float_format=lambda x: f'{x:,.2f}'))

# ─────────────────────────────────────────────────────────────────────────────
# 3. Classement composite (rang moyen sur sMAPE, RMSE, Pearson et Theil U2)
# ─────────────────────────────────────────────────────────────────────────────
# Les métriques sont classées telles qu'affichées dans les tableaux LaTeX
# (_DEC_VAL décimales) : des valeurs affichées identiques --- les totaux Emploi et
# Luminosité, égaux à l'agrégat par construction, ne diffèrent que par un bruit de
# calcul de l'ordre de 1e-13 --- reçoivent le même rang (le plus favorable, 'min'),
# et deux modèles de même rang moyen la même position.
_DEC_VAL = {'MAPE': 1, 'RMSE': 1, 'Pearson': 3, 'Theil_U2': 3}

def _liste_et(_l):
    """['a', 'b', 'c'] -> 'a, b et c' (énumération des notes)."""
    _l = [str(_x) for _x in _l]
    return ', '.join(_l[:-1]) + ' et ' + _l[-1] if len(_l) > 1 else ''.join(_l)

def _classement_composite(df):
    """Rang moyen sur sMAPE, RMSE, Pearson (plus haut = mieux) et Theil U2."""
    _R = df.copy()
    _aff = {c: _R[c].map(lambda v, d=d: float(f"{v:.{d}f}") if pd.notna(v) else np.nan)
            for c, d in _DEC_VAL.items()}
    _R['rang_MAPE']    = _aff['MAPE'].rank(method='min')
    _R['rang_RMSE']    = _aff['RMSE'].rank(method='min')
    _R['rang_Pearson'] = (-_aff['Pearson']).rank(method='min')   # plus haut = mieux
    _R['rang_TheilU2'] = _aff['Theil_U2'].rank(method='min')
    _R['Rang_moyen']   = _R[['rang_MAPE', 'rang_RMSE',
                             'rang_Pearson', 'rang_TheilU2']].mean(axis=1)
    _C = (_R[['Modele', 'MAPE', 'RMSE', 'Pearson', 'Theil_U2', 'Rang_moyen']]
          .sort_values(['Rang_moyen', 'Modele'])
          .reset_index(drop=True))
    _C.insert(0, 'Position', _C['Rang_moyen'].rank(method='min').astype(int))
    return _C

VALIDATION_CLASSEMENT = _classement_composite(VALIDATION_GLOBAL)

print("\n  --- Classement composite des modèles vs StatCan ---")
print(VALIDATION_CLASSEMENT.to_string(index=False,
                                       float_format=lambda x: f'{x:,.2f}'))

# ─────────────────────────────────────────────────────────────────────────────
# 4. Export Excel multi-feuilles
# ─────────────────────────────────────────────────────────────────────────────
_path_val_xl = os.path.join(tab_dir, "tableau_validation_externe_StatCan.xlsx")
try:
    with pd.ExcelWriter(_path_val_xl, engine="openpyxl") as _xl:
        VALIDATION_GLOBAL.to_excel(_xl, sheet_name='Global',     index=False)
        VALIDATION_PAR_MINE.to_excel(_xl, sheet_name='Par_mine', index=False)
        VALIDATION_CLASSEMENT.to_excel(_xl, sheet_name='Classement', index=False)
        # Pivot MAPE par mine x modele
        _piv_mape = (VALIDATION_PAR_MINE
                     .pivot(index='Mine', columns='Modele', values='MAPE')
                     .round(2))
        _piv_mape.to_excel(_xl, sheet_name='MAPE_pivot')
    print(f"\n  ✔ Excel exporté : {_path_val_xl}")
except Exception as _e:
    print(f"  ⚠ Export Excel échoué : {_e}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Table LaTeX — Classement composite
# ─────────────────────────────────────────────────────────────────────────────
_path_val_tex = os.path.join(tab_dir, "tableau_validation_externe_StatCan.tex")
try:
    with open(_path_val_tex, 'w', encoding='utf-8') as _f:
        _f.write("\\begin{table}[htbp]\n\\centering\n")
        _f.write("\\caption{Validation externe des " + _n_mod_val_mots
                 + " modèles par rapport à la "
                 "référence Statistique Canada (PIB minier décomposé en "
                 "VAOA~+~VAF~+~SAMP) : " + str(_n_val_cells) + " cellules (mine~$\\times$~année) "
                 "communes, " + _fen_val_cells
                 + ("" if _bornes_val_mine_unique else " (" + _bornes_val_mine + ")") + "}\n")
        _f.write("\\label{tab:validation_externe_statcan}\n")
        _f.write("\\begin{tabular}{clrrrrr}\n\\hline\\hline\n")
        _f.write("Rang & Modèle & sMAPE\\,\\% & RMSE (M\\$) & "
                 "Corr.\\ Pearson & Theil U$_2$ & Rang moyen \\\\\n")
        _f.write("\\hline\n")
        for _, _r in VALIDATION_CLASSEMENT.iterrows():
            _f.write(
                f"{int(_r['Position'])} & {'MCO' if _r['Modele'] == 'OLS (MCO)' else _r['Modele']} & "
                f"{_fmt_fr(_r['MAPE'], _DEC_VAL['MAPE'])} & {_fmt_fr(_r['RMSE'], _DEC_VAL['RMSE'])} & "
                f"{_fmt_fr(_r['Pearson'], _DEC_VAL['Pearson'])} & {_fmt_fr(_r['Theil_U2'], _DEC_VAL['Theil_U2'])} & "
                f"{_fmt_fr(_r['Rang_moyen'], 2)} \\\\\n"
            )
        _f.write("\\hline\\hline\n\\end{tabular}\n")
        # Note sous le tableau, dans un paragraphe de la largeur du texte : dans une
        # cellule \multicolumn{7}{l}, elle ne passait pas à la ligne et élargissait
        # le tableau au-delà de la page.
        _f.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize\n"
                 "\\textit{Note :} sMAPE : moyenne, sur les cellules où $m$ et $s$ ne sont pas "
                 "tous deux nuls, de l'erreur absolue symétrique en pourcentage "
                 "$100\\,|m - s|\\,/\\,[(|m| + |s|)/2]$, où $m$ est l'estimation du modèle et $s$ "
                 "la valeur StatCan. "
                 "Theil U$_2$ : RMSE du modèle rapportée à celle de la prévision naïve (valeur "
                 "StatCan de la même mine l'année précédente) ; U$_2 < 1$ : le modèle fait mieux que "
                 "cette prévision. Rang moyen : moyenne des rangs obtenus sur les quatre métriques.\n"
                 "\\end{minipage}\n\\end{table}\n")
    print(f"  ✔ LaTeX exporté : {_path_val_tex}")
except Exception as _e:
    print(f"  ⚠ Export LaTeX échoué : {_e}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Scatter plots — modèle vs StatCan (5 sous-graphiques + droite 1:1)
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        11,
    'axes.titlesize':   12,
    'axes.labelsize':   11,
    'axes.linewidth':   0.8,
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
})

fig_val, axes_val = plt.subplots(2, 3, figsize=(15, 9.5), facecolor='white')
axes_val_flat = axes_val.flatten()

for _ax_v, (_nom_m, _col_m) in zip(axes_val_flat, _MODELES_VAL.items()):
    _df_v = _BASE_VAL[['Mine_Label', _col_m, _BENCHMARK]].dropna()
    if _df_v.empty:
        _ax_v.set_visible(False); continue
    # Scatter coloré par mine
    for _mine_lab, _grp in _df_v.groupby('Mine_Label'):
        _c_v = _C_MINE.get(_mine_lab, '#888888')
        _ax_v.scatter(_grp[_BENCHMARK], _grp[_col_m],
                      color=_c_v, alpha=0.75, s=36, edgecolor='white',
                      linewidth=0.5, label=_mine_lab, zorder=3)
    # Droite 1:1
    _lim = max(_df_v[[_col_m, _BENCHMARK]].max().max(), 1)
    _ax_v.plot([0, _lim], [0, _lim], color='#222222', linestyle='--',
               linewidth=1.2, zorder=2, label='1:1')
    # Annotation R, MAPE
    _met = next(d for d in _VAL_GLOBAL_ROWS if d['Modele'] == _nom_m)
    _txt = (f"$r$ = {_fr(_met['Pearson'], 3)}\n"
            f"sMAPE = {_fr(_met['MAPE'], 1)} %\n"
            f"Theil $U_2$ = {_fr(_met['Theil_U2'], 2)}\n"
            f"$n$ = {_met['n']}")
    _ax_v.text(0.04, 0.96, _txt, transform=_ax_v.transAxes,
               va='top', fontsize=9, family='serif',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                         edgecolor='#CCCCCC', alpha=0.92))
    _ax_v.set_xlabel("PIB StatCan (M\\$ CAD 2017)")
    _ax_v.set_ylabel(f"PIB {_nom_m} (M\\$ CAD 2017)")
    _ax_v.set_title(f"{_nom_m} par rapport à StatCan", fontweight='bold')
    _ax_v.set_xlim(0, _lim * 1.05)
    _ax_v.set_ylim(0, _lim * 1.05)
    _ax_v.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
    _ax_v.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
    _ax_v.spines['top'].set_visible(False)
    _ax_v.spines['right'].set_visible(False)
    _ax_v.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC')
    _ax_v.set_axisbelow(True)
    _ax_v.legend(fontsize=7.5, framealpha=0.9, loc='lower right', ncol=1)

# Masquer les cases inutilisées (si moins de modèles que de cases en 2x3)
for _ax_vide in axes_val_flat[len(_MODELES_VAL):]:
    _ax_vide.set_visible(False)

plt.suptitle("Validation externe — comparaison des modèles à Statistique Canada\n"
             "Diagrammes de dispersion (droite 1:1 en pointillés)",
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
_fp_val_scat = os.path.join(fig_dir, "validation_externe_StatCan_scatter.png")
plt.savefig(_fp_val_scat, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Scatter plots sauvegardés : {_fp_val_scat}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Bland-Altman — différence (modèle − StatCan) vs moyenne
# ─────────────────────────────────────────────────────────────────────────────
fig_ba, axes_ba = plt.subplots(2, 3, figsize=(15, 9.5), facecolor='white')
axes_ba_flat = axes_ba.flatten()

for _ax_b, (_nom_m, _col_m) in zip(axes_ba_flat, _MODELES_VAL.items()):
    _df_b = _BASE_VAL[['Mine_Label', _col_m, _BENCHMARK]].dropna()
    if _df_b.empty:
        _ax_b.set_visible(False); continue
    _moy  = (_df_b[_col_m] + _df_b[_BENCHMARK]) / 2
    _diff = _df_b[_col_m] - _df_b[_BENCHMARK]
    _mean_d = float(_diff.mean())
    _sd_d   = float(_diff.std(ddof=1))
    _loa_up = _mean_d + 1.96 * _sd_d
    _loa_lo = _mean_d - 1.96 * _sd_d
    for _mine_lab, _grp_idx in _df_b.groupby('Mine_Label').groups.items():
        _c_b = _C_MINE.get(_mine_lab, '#888888')
        _ax_b.scatter(_moy.loc[_grp_idx], _diff.loc[_grp_idx],
                      color=_c_b, alpha=0.75, s=34, edgecolor='white',
                      linewidth=0.5, label=_mine_lab, zorder=3)
    _ax_b.axhline(_mean_d, color='#222222', linewidth=1.5, linestyle='-',
                  label=f'Biais = {_fr(round(_mean_d, 1) + 0.0, 1)}')
    _ax_b.axhline(_loa_up, color='#C0392B', linewidth=1.0, linestyle='--',
                  label=f'±1,96·σ = ±{_fr(1.96*_sd_d, 1)}')
    _ax_b.axhline(_loa_lo, color='#C0392B', linewidth=1.0, linestyle='--')
    _ax_b.axhline(0, color='#888888', linewidth=0.6, linestyle=':')
    _ax_b.set_xlabel("Moyenne (Modèle, StatCan) (M\\$ CAD 2017)")
    _ax_b.set_ylabel(f"{_nom_m} $-$ StatCan (M\\$ CAD 2017)")
    _ax_b.set_title(f"Bland-Altman : {_nom_m}", fontweight='bold')
    _ax_b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
    _ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fr(v)))
    _ax_b.spines['top'].set_visible(False)
    _ax_b.spines['right'].set_visible(False)
    _ax_b.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC')
    _ax_b.set_axisbelow(True)
    _ax_b.legend(fontsize=7.5, framealpha=0.9, loc='best', ncol=1)

for _ax_vide in axes_ba_flat[len(_MODELES_VAL):]:
    _ax_vide.set_visible(False)

plt.suptitle("Validation externe — diagrammes de Bland-Altman\n"
             "Biais (trait plein) et limites d’accord ±1,96·σ (pointillés rouges)",
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
_fp_val_ba = os.path.join(fig_dir, "validation_externe_StatCan_BlandAltman.png")
plt.savefig(_fp_val_ba, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Bland-Altman sauvegardés : {_fp_val_ba}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Bar chart — Classement composite (rang moyen)
# ─────────────────────────────────────────────────────────────────────────────
fig_rank, ax_rank = plt.subplots(figsize=(10, 5.5), facecolor='white')
_palette_rank = ['#27AE60', '#3498DB', '#F39C12', '#9B59B6', '#C0392B', '#B03A6B']
_bars = ax_rank.barh(
    VALIDATION_CLASSEMENT['Modele'][::-1],
    VALIDATION_CLASSEMENT['Rang_moyen'][::-1],
    color=_palette_rank[:len(VALIDATION_CLASSEMENT)][::-1],
    alpha=0.85, edgecolor='white', linewidth=1.0,
)
for _i, _r in enumerate(VALIDATION_CLASSEMENT[::-1].itertuples()):
    ax_rank.text(_r.Rang_moyen + 0.05, _i,
                 f"  sMAPE={_fr(_r.MAPE, 1)} %  |  r={_fr(_r.Pearson, 2)}",
                 va='center', fontsize=9, family='serif')
ax_rank.set_xlabel("Rang moyen (1 = meilleur accord avec StatCan)", fontsize=11)
ax_rank.set_title("Classement composite des modèles par rapport à Statistique Canada",
                  fontsize=12, fontweight='bold')
ax_rank.invert_yaxis()
ax_rank.spines['top'].set_visible(False)
ax_rank.spines['right'].set_visible(False)
ax_rank.xaxis.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC')
ax_rank.set_axisbelow(True)
plt.tight_layout()
_fp_val_rank = os.path.join(fig_dir, "validation_externe_StatCan_classement.png")
plt.savefig(_fp_val_rank, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Classement sauvegardé : {_fp_val_rank}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. VALIDATION COMPLÉMENTAIRE — PIB TOTAL ANNUEL (somme sur les 5 mines)
#
# Justification : le test cellule (Mine × Année) pénalise toute erreur
# d'allocation entre mines. Cette validation complémentaire compare la
# SOMME annuelle des PIB estimés aux 5 mines à la SOMME StatCan.
# Les erreurs d'allocation se compensent — c'est un test plus lenient
# qui répond uniquement à : « le modèle estime-t-il correctement le PIB
# minier total du Nunavut ? »
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "-" * 78)
print("  VALIDATION COMPLÉMENTAIRE — PIB MINIER TOTAL ANNUEL vs StatCan")
print("-" * 78)

# Agrégation par année : somme sur les 5 mines (Goose incluse via TABLE_COMP)
_cols_a_sommer = list(_MODELES_VAL.values()) + [_BENCHMARK]
_BASE_VAL_TOT = (
    _BASE_VAL[['Annee'] + _cols_a_sommer]
    .groupby('Annee', as_index=False)
    .sum(min_count=1)            # min_count=1 → NaN si aucune valeur non-nulle
)

# Années où la référence et les modèles validés sont tous disponibles, calculées
# pour que la légende du tableau des totaux ne puisse pas se périmer.
_VAL_TOT_COMM = _BASE_VAL_TOT[
    ['Annee', _BENCHMARK] + list(_MODELES_VAL.values())
].dropna()
_n_val_tot = int(len(_VAL_TOT_COMM))
_fen_val_tot = (str(int(_VAL_TOT_COMM['Annee'].min())) + '--'
                + str(int(_VAL_TOT_COMM['Annee'].max())))

# Calcul des métriques sur les totaux annuels
_VAL_TOTAL_ROWS = []
for _nom_m, _col_m in _MODELES_VAL.items():
    _m = _metrics_vs_sc(_BASE_VAL_TOT[_col_m], _BASE_VAL_TOT[_BENCHMARK])
    _m['Modele'] = _nom_m
    _VAL_TOTAL_ROWS.append(_m)
VALIDATION_TOTAL = pd.DataFrame(_VAL_TOTAL_ROWS)[
    ['Modele', 'n', 'MAE', 'RMSE', 'MAPE', 'Biais',
     'Pearson', 'Spearman', 'Theil_U2']
].sort_values('MAPE')

print("\n  --- Métriques sur PIB minier TOTAL annuel (2005–2024) ---")
print(VALIDATION_TOTAL.to_string(index=False,
                                 float_format=lambda x: f'{x:,.2f}'))

# Classement composite sur totaux (mêmes règles que le classement par cellule)
VALIDATION_TOTAL_CLASSEMENT = _classement_composite(VALIDATION_TOTAL)
print("\n  --- Classement composite sur totaux annuels ---")
print(VALIDATION_TOTAL_CLASSEMENT.to_string(
    index=False, float_format=lambda x: f'{x:,.2f}'))

# Comparaison des deux classements (cellule vs total)
_CMP_CLASS = (VALIDATION_CLASSEMENT[['Modele', 'Position']]
              .rename(columns={'Position': 'Rang_cellule'})
              .merge(
                  VALIDATION_TOTAL_CLASSEMENT[['Modele', 'Position']]
                  .rename(columns={'Position': 'Rang_total'}),
                  on='Modele', how='outer'))
_CMP_CLASS['Ecart_rang'] = (_CMP_CLASS['Rang_total']
                            - _CMP_CLASS['Rang_cellule'])
print("\n  --- Comparaison rangs : cellule (Mine × Année) vs total annuel ---")
print(_CMP_CLASS.to_string(index=False))
print("  (Ecart_rang > 0 → le modèle gagne au test total ce qu'il perd au "
      "test d'allocation cellule par cellule)")

# Ajout aux exports Excel
try:
    with pd.ExcelWriter(_path_val_xl, engine="openpyxl",
                        mode='a', if_sheet_exists='replace') as _xl:
        VALIDATION_TOTAL.to_excel(_xl, sheet_name='Total_annuel', index=False)
        VALIDATION_TOTAL_CLASSEMENT.to_excel(
            _xl, sheet_name='Classement_total', index=False
        )
        _CMP_CLASS.to_excel(_xl, sheet_name='Comparaison_rangs', index=False)
        _BASE_VAL_TOT.to_excel(_xl, sheet_name='Series_totaux', index=False)
    print(f"  ✔ Feuilles 'Total_annuel' / 'Classement_total' ajoutées : "
          f"{_path_val_xl}")
except Exception as _e:
    print(f"  ⚠ Ajout Excel échoué : {_e}")

# Table LaTeX dédiée pour le test total
_path_val_tex_tot = os.path.join(
    tab_dir, "tableau_validation_externe_StatCan_total.tex"
)
try:
    with open(_path_val_tex_tot, 'w', encoding='utf-8') as _f:
        _f.write("\\begin{table}[htbp]\n\\centering\n")
        _f.write("\\caption{Validation externe sur le PIB minier total annuel "
                 "(somme des cinq mines) par rapport à la référence Statistique "
                 "Canada, " + str(_n_val_tot) + " années communes, "
                 + _fen_val_tot + "}\n")
        _f.write("\\label{tab:validation_externe_statcan_total}\n")
        _f.write("\\begin{tabular}{clrrrrr}\n\\hline\\hline\n")
        _f.write("Rang & Modèle & sMAPE\\,\\% & RMSE (M\\$) & "
                 "Corr.\\ Pearson & Theil U$_2$ & Rang moyen \\\\\n")
        _f.write("\\hline\n")
        for _, _r in VALIDATION_TOTAL_CLASSEMENT.iterrows():
            _f.write(
                f"{int(_r['Position'])} & {'MCO' if _r['Modele'] == 'OLS (MCO)' else _r['Modele']} & "
                f"{_fmt_fr(_r['MAPE'], _DEC_VAL['MAPE'])} & {_fmt_fr(_r['RMSE'], _DEC_VAL['RMSE'])} & "
                f"{_fmt_fr(_r['Pearson'], _DEC_VAL['Pearson'])} & {_fmt_fr(_r['Theil_U2'], _DEC_VAL['Theil_U2'])} & "
                f"{_fmt_fr(_r['Rang_moyen'], 2)} \\\\\n"
            )
        _f.write("\\hline\\hline\n\\end{tabular}\n")
        # Note sous le tableau, de la largeur du texte. Texte fixe : Emploi et Luminosité
        # reproduisent par construction l'agrégat que répartit la référence (écarts nuls,
        # premier rang partagé), quels que soient les résultats.
        _f.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize\n"
                 "\\textit{Note :} Mêmes métriques qu'au "
                 "tableau~\\ref{tab:validation_externe_statcan}, calculées sur le total annuel "
                 "des cinq mines ; pour le Theil U$_2$, la prévision naïve est le total StatCan de "
                 "l'année précédente. Emploi et Luminosité reproduisent par construction l'agrégat que "
                 "répartit aussi la référence : leurs écarts sont nuls et ils partagent le "
                 "premier rang.\n"
                 "\\end{minipage}\n\\end{table}\n")
    print(f"  ✔ LaTeX (total) exporté : {_path_val_tex_tot}")
except Exception as _e:
    print(f"  ⚠ Export LaTeX (total) échoué : {_e}")

# Figure : série temporelle des totaux + scatter modèle vs StatCan (totaux)
plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        11,
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
})

fig_tot, (ax_tot_ts, ax_tot_sc) = plt.subplots(
    1, 2, figsize=(15, 5.5), facecolor='white'
)

# (a) Série temporelle des totaux
_palette_mod = {
    'Emploi':        '#2C5F8A',
    'OLS (MCO)':     '#C0392B',
    'Chen':          '#7D3C98',
    'Score pondéré': '#D68910',
    'Luminosité':    '#B03A6B',
}
ax_tot_ts.plot(_BASE_VAL_TOT['Annee'], _BASE_VAL_TOT[_BENCHMARK],
               color='#000000', linewidth=2.6, marker='D', markersize=6,
               label='StatCan (référence)', zorder=10)
for _nom_m, _col_m in _MODELES_VAL.items():
    ax_tot_ts.plot(_BASE_VAL_TOT['Annee'], _BASE_VAL_TOT[_col_m],
                   color=_palette_mod.get(_nom_m, '#888888'),
                   linewidth=1.6, marker='o', markersize=4,
                   alpha=0.85, label=_nom_m, zorder=5)
ax_tot_ts.set_xlabel("Année", fontsize=11)
ax_tot_ts.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax_tot_ts.set_ylabel("PIB minier total (M\\$ CAD 2017)", fontsize=11)
ax_tot_ts.set_title("Série temporelle des PIB totaux par modèle",
                    fontsize=12, fontweight='bold')
ax_tot_ts.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda v, _: _fr(v))
)
ax_tot_ts.legend(fontsize=9, framealpha=0.92, edgecolor='#CCCCCC', ncol=2)
ax_tot_ts.spines['top'].set_visible(False)
ax_tot_ts.spines['right'].set_visible(False)
ax_tot_ts.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC')
ax_tot_ts.set_axisbelow(True)

# (b) Scatter totaux vs StatCan (tous modèles superposés)
_lim_tot = max(_BASE_VAL_TOT[_cols_a_sommer].max().max(), 1)
ax_tot_sc.plot([0, _lim_tot], [0, _lim_tot], color='#222222',
               linestyle='--', linewidth=1.2, label='1:1', zorder=2)
for _nom_m, _col_m in _MODELES_VAL.items():
    _df_t = _BASE_VAL_TOT[[_BENCHMARK, _col_m]].dropna()
    if _df_t.empty:
        continue
    ax_tot_sc.scatter(_df_t[_BENCHMARK], _df_t[_col_m],
                      color=_palette_mod.get(_nom_m, '#888888'),
                      s=42, alpha=0.85, edgecolor='white', linewidth=0.5,
                      label=_nom_m, zorder=4)
ax_tot_sc.set_xlabel("PIB total StatCan (M\\$ CAD 2017)", fontsize=11)
ax_tot_sc.set_ylabel("PIB total modèle (M\\$ CAD 2017)", fontsize=11)
ax_tot_sc.set_title("Totaux annuels : modèles par rapport à StatCan",
                    fontsize=12, fontweight='bold')
ax_tot_sc.set_xlim(0, _lim_tot * 1.05)
ax_tot_sc.set_ylim(0, _lim_tot * 1.05)
ax_tot_sc.xaxis.set_major_formatter(
    mticker.FuncFormatter(lambda v, _: _fr(v))
)
ax_tot_sc.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda v, _: _fr(v))
)
ax_tot_sc.legend(fontsize=9, framealpha=0.92, edgecolor='#CCCCCC',
                 loc='upper left')
ax_tot_sc.spines['top'].set_visible(False)
ax_tot_sc.spines['right'].set_visible(False)
ax_tot_sc.grid(True, linestyle=':', linewidth=0.5, color='#CCCCCC')
ax_tot_sc.set_axisbelow(True)

plt.suptitle("Validation externe sur le PIB minier total annuel (par rapport à StatCan)",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
_fp_val_tot = os.path.join(fig_dir, "validation_externe_StatCan_total.png")
plt.savefig(_fp_val_tot, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure totaux sauvegardée : {_fp_val_tot}")

plt.rcdefaults()
print("\n  ✔ Validation externe vs StatCan terminée.")
print("=" * 78 + "\n")


#%% GRAPHIQUE VALIDATION DES DONNÉES
################################################################################


# ── Style académique global ───────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        12,
    'axes.titlesize':   13,
    'axes.labelsize':   12,
    'xtick.labelsize':  11,
    'ytick.labelsize':  11,
    'axes.linewidth':   0.8,
    'axes.edgecolor':   '#333333',
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'grid.color':       '#CCCCCC',
    'grid.linewidth':   0.6,
})

# Palette par mine _couleurs_val / _labels_val : définie avant la Figure 3
# (production minière par mine), qui l'utilise aussi.

# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 : Production des entreprises minières
# ══════════════════════════════════════════════════════════════════════════════
# Production : les 4 mines productrices sur 2010-2024, dans l'ordre de _labels_val[:4].
# Mine Goose (Back River) : aucune production avant 2025 → pas de série de production
# dans DONNEES_NUNAVUT (hors période) ; elle n'apparaît donc pas dans cette figure.
_cols_prod_val = ['GPMB_CAD_EN', 'GPM_CAD_EN', 'GPHB_CAD_EN', 'IPB_CAD_EN']
DATA_PROD = DONNEES_NUNAVUT[_cols_prod_val].fillna(0).values
DATA_GRAPH_PIB = DATA_PIB_DN_2009_2024[['Annee', 'PIB_REEL', 'VAEMP_EN', 'VAOA_EN', 'VAF_EN', 'VAEM_EN', 'SAMP_EN']].fillna(0).values
years = DONNEES_NUNAVUT['Annee'].values
DATA_PROD = np.array(DATA_PROD)

fig, ax = plt.subplots(figsize=(10, 6))

bottom = np.zeros(len(years))
for i in range(DATA_PROD.shape[1]):
    ax.fill_between(years, bottom, bottom + DATA_PROD[:, i],
                    color=_couleurs_val[i], label=_labels_val[i], alpha=0.8)
    bottom += DATA_PROD[:, i]

ax.set_xlabel('Année', fontweight='bold', fontsize=12, labelpad=5)
ax.set_ylabel('Production en million $ CAD', fontweight='bold', fontsize=12, labelpad=5)
#ax.set_title('Production des entreprises minières au Nunavut',
#             fontsize=13, fontweight='bold', pad=10, fontfamily='serif')

ax.set_xticks(years)
ax.set_xticklabels([str(int(y)) for y in years], rotation=45, ha='right')
ax.set_xlim([2010, 2024])

ax.legend(loc='best', fontsize=10, framealpha=0.92, edgecolor='#CCCCCC')
ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#AAAAAA', zorder=0)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)

ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(0.7)
ax.spines['bottom'].set_linewidth(0.7)

plt.tight_layout()
_fig_path = os.path.join(fig_dir, "validation_production_mines.png")
plt.savefig(_fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure sauvegardée : {_fig_path}")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 2b : Emplois par mine (barres groupées)
# ══════════════════════════════════════════════════════════════════════════════
_mines_empl     = ['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay', 'Mine_Baffinland', 'Mine_Goose']
_labels_empl    = ['Mine Meadowbank', 'Mine Meliadine', 'Mine Hope Bay', 'Mine Baffinland', 'Mine Goose']
_annees_empl    = TABLE_EMPLOI['Annee'].values
# reindex : si 'Mine_Goose' (= Total_Empl_BR renommé, modèle Score) n'est pas encore dans
# TABLE_EMPLOI, la colonne est créée à 0 au lieu de lever un KeyError.
_data_empl      = TABLE_EMPLOI.reindex(columns=_mines_empl).fillna(0).values   # shape : (n_annees, 5)

fig, ax = plt.subplots(figsize=(11, 6))

_n_mines   = len(_mines_empl)
_x         = np.arange(len(_annees_empl))
_bar_width = 0.8 / _n_mines

for i in range(_n_mines):
    ax.bar(_x + i * _bar_width - 0.4 + _bar_width / 2,
           _data_empl[:, i],
           width=_bar_width,
           color=_couleurs_val[i],
           edgecolor='white',
           linewidth=0.5,
           label=_labels_empl[i])

ax.set_xlabel('Année', fontweight='bold', fontsize=12, labelpad=5)
ax.set_ylabel("Nombre d’emplois", fontweight='bold', fontsize=12, labelpad=5)
#ax.set_title('Emplois par mine au Nunavut (2009–2022)',
#             fontsize=13, fontweight='bold', pad=10, fontfamily='serif')

ax.set_xticks(_x)
ax.set_xticklabels([str(int(a)) for a in _annees_empl], rotation=45, ha='right')

ax.legend(loc='best', fontsize=10, framealpha=0.92, edgecolor='#CCCCCC')
ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#AAAAAA', zorder=0)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(0.7)
ax.spines['bottom'].set_linewidth(0.7)

plt.tight_layout()
_fig_path = os.path.join(fig_dir, "validation_emploi_mines.png")
plt.savefig(_fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure sauvegardée : {_fig_path}")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 2c : Dépenses d'investissement par mine (aires empilées)
# ══════════════════════════════════════════════════════════════════════════════
# Même présentation que la figure de production. DI des cinq mines en M$ CAD de
# 2017 (DIxxCA_EN = DIxxUS × TAUSCAD / IPCAJUSTE), sur les années où l'une des
# quatre premières mines déclare une DI (première : 2007), et jusqu'à ANNEE_FIN_DI
# (DI postérieures non utilisées, années non allouées dans la clé). Une DI non déclarée est tracée à 0
# (part nulle dans la clé). Jericho, hors panel, n'est pas tracée.
_cols_di_val = ['DIMBCA_EN', 'DIMCA_EN', 'DIHBCA_EN', 'DIBCA_EN', 'DIBRCA_EN']
_masque_di   = ((DONNEES_NUNAVUT['Annee'] <= ANNEE_FIN_DI)
                & DONNEES_NUNAVUT[_cols_di_val[:-1]].notna().any(axis=1))
_annees_di   = DONNEES_NUNAVUT.loc[_masque_di, 'Annee'].values
_data_di     = DONNEES_NUNAVUT.loc[_masque_di, _cols_di_val].fillna(0).values

fig, ax = plt.subplots(figsize=(10, 6))

_bas_di = np.zeros(len(_annees_di))
for i in range(_data_di.shape[1]):
    ax.fill_between(_annees_di, _bas_di, _bas_di + _data_di[:, i],
                    color=_couleurs_val[i], label=_labels_val[i], alpha=0.8)
    _bas_di += _data_di[:, i]

ax.set_xlabel('Année', fontweight='bold', fontsize=12, labelpad=5)
ax.set_ylabel("Dépenses d’investissement (M\\$ CAD 2017)", fontweight='bold', fontsize=12, labelpad=5)

ax.set_xticks(_annees_di)
ax.set_xticklabels([str(int(y)) for y in _annees_di], rotation=45, ha='right')
ax.set_xlim([_annees_di.min(), _annees_di.max()])

ax.legend(loc='upper left', fontsize=10, framealpha=0.92, edgecolor='#CCCCCC')
ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#AAAAAA', zorder=0)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(0.7)
ax.spines['bottom'].set_linewidth(0.7)

plt.tight_layout()
_fig_path = os.path.join(fig_dir, "validation_depenses_investissement_mines.png")
plt.savefig(_fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure sauvegardée : {_fig_path}")
print(f"    Années tracées : {int(_annees_di.min())}-{int(_annees_di.max())} ; "
      f"total maximal : {_data_di.sum(axis=1).max():,.1f} M$ en {int(_annees_di[_data_di.sum(axis=1).argmax()])}")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 : Croissance de la Valeur Ajoutée du Secteur Minier
# ══════════════════════════════════════════════════════════════════════════════
_couleurs_recess = [
    [0.00, 0.45, 0.74],  # Bleu
    [0.85, 0.33, 0.10],  # Orange
    [0.93, 0.69, 0.13],  # Or
    [0.49, 0.18, 0.56],  # Violet
    [1.0,  1.0,  0.6],   # Jaune
]
_annees_recession = [2010, 2014, 2017, 2019, 2021]
_largeur = 0.5
_noms_recession = [
    'Ouverture Meadowbank',
    'Ouverture Baffinland',
    'Ouverture Hope Bay',
    'Ouverture Meliadine',
    'Fermeture Hope Bay',
]

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(years, DONNEES_NUNAVUT['Diff_Log_PIB_EN'].values,
        'k', linewidth=1.5, label='PIB réel (Nunavut)')

ax.plot(years, DONNEES_NUNAVUT['Diff_Log_VAEMP_EN'].values,
        color='#C0392B', linewidth=1.5, linestyle='--',
        label='Valeur ajoutée minière')

# Bandes colorées aux années charnières (limites Y avant tracé des bandes)
yl = ax.get_ylim()
for i, annee in enumerate(_annees_recession):
    x1 = annee - _largeur / 2
    x2 = annee + _largeur / 2
    ax.fill_between([x1, x2], yl[0], yl[1],
                    color=_couleurs_recess[i], alpha=0.5, label=_noms_recession[i])

ax.set_xlim([2005, 2024])
ax.set_xticks(range(2005, 2024, 2))
ax.set_ylim([-0.5, 2.5])

ax.set_xlabel('Année', fontweight='bold', fontsize=12, labelpad=5)
ax.set_ylabel('Différence de logarithmes', fontweight='bold', fontsize=12, labelpad=5)
#ax.set_title('Croissance de la Valeur Ajoutée du Secteur Minier',
#             fontsize=13, fontweight='bold', pad=10, fontfamily='serif')

# Légende sans doublons
_handles, _lbls = ax.get_legend_handles_labels()
_by_label = dict(zip(_lbls, _handles))
ax.legend(_by_label.values(), _by_label.keys(), loc='best', fontsize=10,
          framealpha=0.92, edgecolor='#CCCCCC')

ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#AAAAAA', zorder=0)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(0.7)
ax.spines['bottom'].set_linewidth(0.7)

plt.tight_layout()
_fig_path = os.path.join(fig_dir, "validation_croissance_VA_miniere.png")
plt.savefig(_fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure sauvegardée : {_fig_path}")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 : PIB en fonction de la Luminosité nocturne (DN) — nuage de points 2005-2024
# ══════════════════════════════════════════════════════════════════════════════
_df_piddn = (DN_DONNEES_NUNAVUT_2005_2024[['Annee', 'PIB_EN', 'VIIRS_SUM_RESAMPL']]
             .dropna().sort_values('Annee'))
_annees_pd = _df_piddn['Annee'].values
_pib_pd    = _df_piddn['PIB_EN'].values
_dn_pd     = _df_piddn['VIIRS_SUM_RESAMPL'].values

# Corrélation + régression linéaire simple (pour la droite d'ajustement)
_corr_pd = np.corrcoef(_dn_pd, _pib_pd)[0, 1]
_slope, _intercept = np.polyfit(_dn_pd, _pib_pd, 1)
_x_fit = np.linspace(_dn_pd.min(), _dn_pd.max(), 100)
_y_fit = _slope * _x_fit + _intercept

fig, ax = plt.subplots(figsize=(10, 6))

# Nuage de points coloré par année
_sc = ax.scatter(_dn_pd, _pib_pd, c=_annees_pd, cmap='viridis',
                 s=70, edgecolor='white', linewidth=0.8, zorder=3)

# Droite d'ajustement
ax.plot(_x_fit, _y_fit, color='#C0392B', linewidth=1.8, linestyle='--',
        label=f"Ajustement linéaire (pente = {_fr(_slope, 2)})", zorder=2)

# Étiquettes d'année pour chaque point
for _x, _y, _a in zip(_dn_pd, _pib_pd, _annees_pd):
    ax.annotate(str(int(_a)), (_x, _y),
                xytext=(5, 4), textcoords='offset points',
                fontsize=8, color='#555555')

# Colorbar pour l'année
_cbar = fig.colorbar(_sc, ax=ax, shrink=0.85, pad=0.02)
_cbar.set_label('Année', fontsize=10)
_cbar.ax.tick_params(labelsize=9)

ax.set_xlabel('Luminosité nocturne (VIIRS, somme)',
              fontweight='bold', fontsize=12, labelpad=5)
ax.set_ylabel('PIB réel (M$ enchaînés 2017)',
              fontweight='bold', fontsize=12, labelpad=5)
#ax.set_title('Figure 4 : PIB réel en fonction de la luminosité nocturne (2005–2024)',
#             fontsize=13, fontweight='bold', pad=10, fontfamily='serif')

# Annotation corrélation
ax.text(0.03, 0.97, f"Corrélation (Pearson) = {_fr(_corr_pd, 3)}\nN = {len(_pib_pd)}",
        transform=ax.transAxes, ha='left', va='top',
        fontsize=10, fontstyle='italic',
        bbox=dict(facecolor='white', edgecolor='#CCCCCC', alpha=0.85))

ax.legend(loc='lower right', fontsize=10, framealpha=0.92, edgecolor='#CCCCCC')
ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#AAAAAA', zorder=0)
ax.xaxis.grid(True, linestyle=':', linewidth=0.6, color='#AAAAAA', zorder=0)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(0.7)
ax.spines['bottom'].set_linewidth(0.7)

plt.tight_layout()
_fig_path = os.path.join(fig_dir, "validation_pib_dn.png")
plt.savefig(_fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure sauvegardée : {_fig_path}")

# ── Réinitialiser les paramètres matplotlib par défaut ───────────────────────
plt.rcdefaults()
print("\n  ✔ Tous les graphiques de validation ont été générés (style mémoire).")


#%% TABLEAUX DE CORRÉLATION — NIVEAUX · LOGARITHMES · TAUX DE CROISSANCE
################################################################################
# Variables : PIB_EN, VAEMP_EN, SAMP_EN, VAF_EN, VAOA_EN, PROD_MINE_CAD_EN
#             (= somme des productions des mines productrices : Meadowbank,
#             Meliadine, Hope Bay, Baffinland ; Goose = 0 avant 2025),
#             EMPL (Nunavut), Luminosité VIIRS (Nunavut), couverture nuageuse
# Trois matrices : niveaux (dollars enchaînés 2017), logarithmes, Δlog
################################################################################

# ── 2. Fusion données économiques + luminosité + emploi + couverture nuageuse ─
_lum = (
    DMSP_VIIRS_2000_2024_NUNAVUT[['Annee',
                                   'VIIRS_SUM_RESAMPL',
                                   'Log_VIIRS_SUM_RESAMPL',
                                   'Diff_Log_VIIRS_SUM_RESAMPL']]
    .copy()
    .rename(columns={
        'VIIRS_SUM_RESAMPL':          'LUM',
        'Log_VIIRS_SUM_RESAMPL':      'Log_LUM',
        'Diff_Log_VIIRS_SUM_RESAMPL': 'Diff_Log_LUM',
    })
)

# Emploi total Nunavut (POPULATION)
_pop = (
    POPULATION[['Annee', 'EMPL', 'Log_EMPL', 'Diff_Log_EMPL']]
    .copy()
)

# Couverture nuageuse annuelle — ⚠ prise dans instrument_composite :
# la colonne "cloud_cover" de cover_total est mal étiquetée (elle est
# identique à l'observabilité, ratio 1.0 toutes années) ; la vraie
# couverture nuageuse (~0.80) est celle d'instrument_composite.
_cov = instrument_composite[['Annee', 'cloud_cover']].copy()
_cov['Log_cloud_cover']      = np.log(_cov['cloud_cover'].clip(lower=1e-10))
_cov['Diff_Log_cloud_cover'] = _cov['Log_cloud_cover'].diff()

_cols_eco_niv = ['Annee',
                 'PIB_EN', 'VAEMP_EN', 'SAMP_EN', 'VAF_EN', 'VAOA_EN',
                 'PROD_MINE_CAD_EN']

_cols_eco_log = ['Annee',
                 'Log_PIB_EN', 'Log_VAEMP_EN', 'Log_SAMP_EN', 'Log_VAF_EN',
                 'Log_VAOA_EN', 'Log_PROD_MINE_CAD_EN']

_cols_eco_tx  = ['Annee',
                 'Diff_Log_PIB_EN', 'Diff_Log_VAEMP_EN', 'Diff_Log_SAMP_EN',
                 'Diff_Log_VAF_EN', 'Diff_Log_VAOA_EN', 'Diff_Log_PROD_MINE_CAD_EN']

_eco_2005_2024 = DONNEES_NUNAVUT[
    (DONNEES_NUNAVUT['Annee'] >= 2005) & (DONNEES_NUNAVUT['Annee'] <= 2024)
]
_lum_2005_2024 = _lum[
    (_lum['Annee'] >= 2005) & (_lum['Annee'] <= 2024)
]
_pop_2005_2024 = _pop[
    (_pop['Annee'] >= 2005) & (_pop['Annee'] <= 2024)
]
_cov_2005_2024 = _cov[
    (_cov['Annee'] >= 2005) & (_cov['Annee'] <= 2024)
]

# Niveaux : éco + emploi + luminosité + couverture nuageuse
_df_niv = (
    pd.merge(_eco_2005_2024[_cols_eco_niv], _pop_2005_2024[['Annee', 'EMPL']],
             on='Annee', how='left')
    .merge(_lum_2005_2024[['Annee', 'LUM']], on='Annee', how='inner')
    .merge(_cov_2005_2024[['Annee', 'cloud_cover']], on='Annee', how='left')
    .drop(columns='Annee')
)

# Logarithmes : éco + emploi + luminosité + couverture nuageuse
_df_log = (
    pd.merge(_eco_2005_2024[_cols_eco_log], _pop_2005_2024[['Annee', 'Log_EMPL']],
             on='Annee', how='left')
    .merge(_lum_2005_2024[['Annee', 'Log_LUM']], on='Annee', how='inner')
    .merge(_cov_2005_2024[['Annee', 'Log_cloud_cover']], on='Annee', how='left')
    .drop(columns='Annee')
)

# Taux de croissance : éco + emploi + luminosité + couverture nuageuse
_df_tx = (
    pd.merge(_eco_2005_2024[_cols_eco_tx], _pop_2005_2024[['Annee', 'Diff_Log_EMPL']],
             on='Annee', how='left')
    .merge(_lum_2005_2024[['Annee', 'Diff_Log_LUM']], on='Annee', how='inner')
    .merge(_cov_2005_2024[['Annee', 'Diff_Log_cloud_cover']], on='Annee', how='left')
    .dropna()
    .drop(columns='Annee')
)

# ── 3. Étiquettes courtes ───────────────────────────────────────────────────
_labels_corr = ['PIB', 'VAEMP', 'SAM', 'VAF', 'VAOA',
                 'Prod.\nminière', 'EMPL', 'Lumin.', 'Couv.\nnuageuse']

# ── 4. Matrices de corrélation ──────────────────────────────────────────────
_corr_niv = _df_niv.corr()
_corr_log = _df_log.corr()
_corr_tx  = _df_tx.corr()

for _mat in (_corr_niv, _corr_log, _corr_tx):
    _mat.index   = _labels_corr
    _mat.columns = _labels_corr

# ── 4. Style académique ─────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':    'serif',
    'font.serif':     ['Times New Roman', 'DejaVu Serif'],
    'font.size':      10,
    'axes.titlesize': 12,
    'figure.dpi':     150,
})

def _heatmap_corr(corr_mat, titre, fichier):
    """Heatmap de corrélation style mémoire — triangle inférieur + diagonale."""
    n = len(corr_mat)
    _vals = corr_mat.values.copy()

    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.cm.RdYlBu_r
    im = ax.imshow(_vals, cmap=cmap, vmin=-1, vmax=1, aspect='auto')

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.025)
    cbar.set_label('Coefficient de corrélation de Pearson', fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_ticks([-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1])

    # Ticks
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(_labels_corr, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(_labels_corr, fontsize=9)
    ax.tick_params(length=0)

    # Valeurs dans chaque cellule
    for i in range(n):
        for j in range(n):
            val = _vals[i, j]
            txt_color = _couleur_texte(im.cmap(im.norm(val)))
            ax.text(j, i, _fr(val, 2),
                    ha='center', va='center', fontsize=7.5,
                    color=txt_color, fontfamily='serif')

    # Lignes de grille légères
    for k in np.arange(-0.5, n, 1):
        ax.axhline(k, color='white', linewidth=0.6)
        ax.axvline(k, color='white', linewidth=0.6)

#    ax.set_title(titre, fontsize=13, fontweight='bold',
#                 pad=12, fontfamily='serif')

    ax.spines[:].set_visible(False)

    plt.tight_layout()
    _p = os.path.join(fig_dir, fichier)
    plt.savefig(_p, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"  ✔ Figure sauvegardée : {_p}")

# ── 5. Génération des 3 figures ─────────────────────────────────────────────
_heatmap_corr(
    _corr_niv,
    'Tableau de corrélation — Niveaux (dollars enchaînés 2017)',
    'corr_niveaux.png'
)

_heatmap_corr(
    _corr_log,
    'Tableau de corrélation — Logarithmes',
    'corr_logarithmes.png'
)

_heatmap_corr(
    _corr_tx,
    'Tableau de corrélation — Taux de croissance (Δ log)',
    'corr_taux_croissance.png'
)

# ── 6. Export Excel (3 feuilles) ─────────────────────────────────────────────
_xl_path = os.path.join(tab_dir, 'tableau_correlations.xlsx')
with pd.ExcelWriter(_xl_path, engine='openpyxl') as _writer:
    _corr_niv.round(3).to_excel(_writer, sheet_name='Niveaux')
    _corr_log.round(3).to_excel(_writer, sheet_name='Logarithmes')
    _corr_tx.round(3).to_excel(_writer, sheet_name='Taux_de_croissance')
print(f"  ✔ Tableau Excel sauvegardé : {_xl_path}")

# ── 7. Export LaTeX (3 fichiers .tex) ────────────────────────────────────────
def _corr_to_latex(corr_mat, titre, caption, label, fichier):
    """
    Génère un fichier .tex avec un tableau de corrélation formaté
    pour un mémoire académique (booktabs, triangle inférieur).
    """
    n = len(corr_mat)
    cols = corr_mat.columns.tolist()

    lines = []
    lines.append(r'\begin{table}[htbp]')
    lines.append(r'  \centering')
    lines.append(r'  \caption{' + caption + r'}')
    lines.append(r'  \label{' + label + r'}')
    lines.append(r'  \small')
    # Colonnes : 1 col label + n cols numériques
    col_fmt = 'l' + 'r' * n
    lines.append(r'  \begin{tabular}{' + col_fmt + r'}')
    lines.append(r'    \toprule')

    # En-tête
    header_labels = [c.replace('\n', ' ') for c in cols]
    lines.append('    & ' + ' & '.join(header_labels) + r' \\')
    lines.append(r'    \midrule')

    # Lignes de données (triangle inférieur + diagonale)
    for i, row_label in enumerate(cols):
        row_label_clean = row_label.replace('\n', ' ')
        cells = []
        for j in range(n):
            if j > i:
                cells.append('')           # triangle supérieur vide
            else:
                val = corr_mat.values[i, j]
                # Mise en gras si |r| >= 0.70 (hors diagonale)
                _v_fmt = _fmt_fr(val, 3)
                if i != j and abs(val) >= 0.70:
                    cells.append(r'\textbf{' + _v_fmt + r'}')
                else:
                    cells.append(_v_fmt)
        lines.append('    ' + row_label_clean + ' & ' + ' & '.join(cells) + r' \\')

    lines.append(r'    \bottomrule')
    lines.append(r'  \end{tabular}')
    lines.append(r'  \begin{minipage}{\linewidth}')
    lines.append(r'    \vspace{2pt}')
    lines.append(r'    \footnotesize \textit{Note :} Les coefficients de corrélation '
                 r'de Pearson sont calculés sur la période 2005--2024. '
                 r'Les valeurs en \textbf{gras} indiquent $|r| \geq 0{,}70$.')
    lines.append(r'  \end{minipage}')
    lines.append(r'\end{table}')

    _tex = '\n'.join(lines)
    _path = os.path.join(fig_dir, fichier)
    with open(_path, 'w', encoding='utf-8') as _f:
        _f.write(_tex)
    print(f"  ✔ LaTeX sauvegardé : {_path}")

_corr_to_latex(
    _corr_niv,
    titre='Corrélation — Niveaux',
    caption='Matrice de corrélation de Pearson --- Niveaux (dollars de 2017, 2005--2024)',
    label='tab:corr_niveaux',
    fichier='corr_niveaux.tex'
)

_corr_to_latex(
    _corr_log,
    titre='Corrélation — Logarithmes',
    caption='Matrice de corrélation de Pearson --- Logarithmes (2005--2024)',
    label='tab:corr_logarithmes',
    fichier='corr_logarithmes.tex'
)

_corr_to_latex(
    _corr_tx,
    titre='Corrélation — Taux de croissance',
    caption='Matrice de corrélation de Pearson --- Taux de croissance ($\Delta \log$, 2005--2024)',
    label='tab:corr_taux_croissance',
    fichier='corr_taux_croissance.tex'
)

plt.rcdefaults()
print("\n  ✔ Tableaux de corrélation générés (niveaux, log, taux de croissance).")


#%% ROBUSTESSE — ANALYSE D'INFLUENCE (Leave-one-out) + RÉGRESSION ROBUSTE (Huber)
###############################################################################
# 1) Influence par observation (Cook's distance, DFFITS, leverage)
# 2) Régression robuste M-estimator (Huber) pour comparaison avec MCO
###############################################################################

from statsmodels.stats.outliers_influence import OLSInfluence

# ─────────────────────────────────────────────────────────────────────────────
# 1) ANALYSE D'INFLUENCE LEAVE-ONE-OUT
# ─────────────────────────────────────────────────────────────────────────────
_inf = OLSInfluence(MODEL_LOG_PIB_DN_PH)

# Seuils usuels
_n_obs_inf = int(MODEL_LOG_PIB_DN_PH.nobs)
_k_inf     = MODEL_LOG_PIB_DN_PH.df_model + 1   # nb régresseurs incluant const
_thr_cook    = 4.0 / _n_obs_inf                 # seuil Cook's distance
_thr_dffits  = 2.0 * np.sqrt(_k_inf / _n_obs_inf)
_thr_lev     = 2.0 * _k_inf / _n_obs_inf        # leverage > 2k/n = point de levier

# Rattacher les années aux indices utilisés dans la régression
_annees_infl = DN_DONNEES_NUNAVUT_2005_2024.loc[
    DN_DONNEES_NUNAVUT_2005_2024.index.isin(data_model.index), "Annee"
].values

INFLUENCE_DIAG = pd.DataFrame({
    "Annee"   : _annees_infl,
    "Cook_d"  : _inf.cooks_distance[0],
    "DFFITS"  : _inf.dffits[0],
    "Leverage": _inf.hat_matrix_diag,
    "Residu_std": _inf.resid_studentized_internal,
})
INFLUENCE_DIAG["Flag_Cook"]    = INFLUENCE_DIAG["Cook_d"]    > _thr_cook
INFLUENCE_DIAG["Flag_DFFITS"]  = INFLUENCE_DIAG["DFFITS"].abs() > _thr_dffits
INFLUENCE_DIAG["Flag_Leverage"] = INFLUENCE_DIAG["Leverage"] > _thr_lev
INFLUENCE_DIAG["N_Flags"]      = (INFLUENCE_DIAG[["Flag_Cook", "Flag_DFFITS", "Flag_Leverage"]]
                                  .sum(axis=1))

print("\n" + "="*80)
print("ANALYSE D'INFLUENCE — MODEL_LOG_PIB_DN_PH (Leave-one-out)")
print("="*80)
print(f"Seuils : Cook_d > {_thr_cook:.4f}  |  |DFFITS| > {_thr_dffits:.4f}  "
      f"|  Leverage > {_thr_lev:.4f}")
print(INFLUENCE_DIAG.round(4).to_string(index=False))
print("\nAnnées flagguées (≥ 1 critère) :")
_flagged = INFLUENCE_DIAG[INFLUENCE_DIAG["N_Flags"] >= 1][["Annee", "N_Flags"]]
print(_flagged.to_string(index=False))

# Graphique Cook's distance par année
fig, ax = plt.subplots(figsize=(10, 5))
_bars = ax.bar(INFLUENCE_DIAG["Annee"].astype(int),
               INFLUENCE_DIAG["Cook_d"],
               color=["#C0392B" if _f else "#1f4e79"
                      for _f in INFLUENCE_DIAG["Flag_Cook"]],
               edgecolor='white', linewidth=0.5)
ax.axhline(_thr_cook, color='gray', linestyle='--', linewidth=1,
           label=f"Seuil 4/N = {_fr(_thr_cook, 3)}")
ax.set_xlabel("Année", fontweight='bold', fontsize=12)
ax.set_ylabel("Distance de Cook", fontweight='bold', fontsize=12)
#ax.set_title("Figure — Analyse d'influence : Cook's distance par année",
#             fontsize=13, fontweight='bold', pad=10, fontfamily='serif')
ax.set_xticks(INFLUENCE_DIAG["Annee"].astype(int))
plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
ax.legend(loc='best', fontsize=10)
ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#AAAAAA')
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
_fig_inf = os.path.join(fig_dir, "influence_cook_distance.png")
plt.savefig(_fig_inf, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure influence sauvegardée : {_fig_inf}")

# Export tableau influence
_path_inf_xlsx = os.path.join(tab_dir, "analyse_influence.xlsx")
INFLUENCE_DIAG.round(4).to_excel(_path_inf_xlsx, index=False)
print(f"Tableau influence enregistré : {_path_inf_xlsx}")

_path_inf_tex = os.path.join(tab_dir, "analyse_influence.tex")
# Tableau écrit directement : en-têtes en français, trois décimales avec virgule,
# oui/non au lieu de True/False, seuils rappelés dans la note.
def _oui_non(b):
    return 'oui' if bool(b) else 'non'

with open(_path_inf_tex, "w", encoding="utf-8") as _f:
    _f.write("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n")
    _f.write("\\caption{Analyse d'influence (retrait d'une année à la fois) --- régression "
             f"territoriale MCO, {int(INFLUENCE_DIAG['Annee'].min())}--{int(INFLUENCE_DIAG['Annee'].max())}}}\n")
    _f.write("\\label{tab:influence}\n\\begin{tabular}{lrrrrcccc}\n\\toprule\n")
    # libellés de deux lignes empilés à interligne simple et alignés en bas (sinon l'interligne 1,5 les écarte de
    # 7,6 mm) ; \vbox{\halign} plutôt qu'un tabular imbriqué, que la passe d'alignement des notes ne sait pas lire
    def _pile_inf(_l1, _l2, _al="r"):
        return ("{\\setstretch{1}\\vbox{\\halign{" + ("\\hfil#" if _al == "r" else "\\hfil#\\hfil")
                + "\\cr " + _l1 + "\\cr " + _l2 + "\\cr}}}")
    _f.write(" & & & & & \\multicolumn{3}{c}{Seuil dépassé} & \\\\\n")
    _f.write("\\cmidrule(lr){6-8}\\noalign{\\vskip -2.2ex}\n")
    _f.write("Année & " + _pile_inf("Distance", "de Cook") + " & DFFITS & Levier & " + _pile_inf("Résidu", "studentisé")
             + " & Cook & DFFITS & Levier & " + _pile_inf("Nombre", "de critères", "c") + " \\\\\n\\midrule\n")
    for _, _r in INFLUENCE_DIAG.iterrows():
        _f.write(f"{int(_r['Annee'])} & {_fmt_fr(_r['Cook_d'], 3)} & {_fmt_fr(_r['DFFITS'], 3)} & "
                 f"{_fmt_fr(_r['Leverage'], 3)} & {_fmt_fr(_r['Residu_std'], 3)} & "
                 f"{_oui_non(_r['Flag_Cook'])} & {_oui_non(_r['Flag_DFFITS'])} & "
                 f"{_oui_non(_r['Flag_Leverage'])} & {int(_r['N_Flags'])} \\\\\n")
    _f.write("\\bottomrule\n\\end{tabular}\n")
    _f.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize\n"
             "\\textit{Note :} Seuils : $4/n = " + _fmt_fr(_thr_cook, 3) + "$ (distance de Cook), "
             "$2\\smash[t]{\\sqrt{k/n}} = " + _fmt_fr(_thr_dffits, 3) + "$ ($|$DFFITS$|$) et "
             "$2k/n = " + _fmt_fr(_thr_lev, 3) + "$ (levier), avec $n = " + str(_n_obs_inf)
             + "$ et $k = " + str(int(_k_inf)) + "$ paramètres ; résidu studentisé interne.\n"
             "\\end{minipage}\n\\end{table}\n")
print(f"LaTeX influence enregistré : {_path_inf_tex}")


# ─────────────────────────────────────────────────────────────────────────────
# 2) RÉGRESSION ROBUSTE M-ESTIMATOR (Huber)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_LOG_PIB_DN_PH_HUBER = sm.RLM(
    y_clean, X_clean,
    M=sm.robust.norms.HuberT()
).fit()

print("\n" + "="*80)
print("RÉGRESSION ROBUSTE (Huber M-estimator) — MODEL_LOG_PIB_DN_PH")
print("="*80)
print(MODEL_LOG_PIB_DN_PH_HUBER.summary())

# Tableau comparatif MCO vs Huber
_lags_hac = int(MODEL_LOG_PIB_DN_PH.cov_kwds['maxlags'])     # retards de Newey-West
# Années signalées par l'analyse d'influence que Huber pondère à la baisse, de la
# plus faible à la plus forte pondération (calculées, non écrites en dur)
_poids_huber = pd.Series(np.asarray(MODEL_LOG_PIB_DN_PH_HUBER.weights),
                         index=INFLUENCE_DIAG['Annee'].astype(int).values)
_an_sig = INFLUENCE_DIAG.loc[INFLUENCE_DIAG['N_Flags'] >= 1, 'Annee'].astype(int)
_an_sig_huber = [int(_a) for _a in
                 _poids_huber[_poids_huber.index.isin(_an_sig) & (_poids_huber < 1).values]
                 .sort_values().index]
stargazer_rob = Stargazer([MODEL_LOG_PIB_DN_PH, MODEL_LOG_PIB_DN_PH_HUBER])
stargazer_rob.title("Robustesse -- MCO (HAC) et régression robuste de Huber")
stargazer_rob.custom_columns(["MCO (HAC)", "Huber robuste"], [1, 1])
stargazer_rob.rename_covariates(_LIB_COV_REG)        # libellés du tableau MCO
stargazer_rob.covariate_order([
    "const", "Log_VIIRS_SUM_RESAMPL",
    "n_mines_exploration", "n_mines_production",
])
stargazer_rob.dependent_variable_name("ln(PIB)")
stargazer_rob.add_custom_notes([
    f"Erreurs-types entre parenthèses : HAC (Newey-West, {_lags_hac} retards) en colonne (1).",
    "Colonne (2) : M-estimateur de Huber"
    + (f", qui réduit notamment le poids {_liste_et(['de ' + str(_a) for _a in _an_sig_huber])}."
       if _an_sig_huber else "."),
    "DN : luminosité nocturne du territoire ; Projets non prod. et Mines prod. : nombres de "
    "projets non producteurs et de mines en production (éq.~\\eqref{eq:ols_loglog}).",
])

_path_rob_html = os.path.join(tab_dir, "robustesse_huber.html")
with open(_path_rob_html, "w", encoding="utf-8") as f:
    f.write(stargazer_rob.render_html())
print(f"HTML robustesse Huber : {_path_rob_html}")

_path_rob_tex = os.path.join(tab_dir, "robustesse_huber.tex")
_latex_rob = stargazer_rob.render_latex()
_latex_rob = _notes_stargazer_sous_tableau(_latex_rob)
_latex_rob = _franciser_stargazer(_latex_rob)
_latex_rob = _latex_rob.replace(
    r'\begin{tabular}',
    r'\footnotesize' + '\n' + r'\begin{tabular}'
)
_latex_rob = _latex_rob.replace(
    r'\end{tabular}',
    r'\end{tabular}'
)
# Injection du label pour permettre les renvois \ref{} dans Overleaf
_latex_rob = _latex_rob.replace(
    r'\end{table}',
    r'  \label{tab:robustesse_huber}' + '\n' + r'\end{table}'
)
with open(_path_rob_tex, "w", encoding="utf-8") as f:
    f.write(_latex_rob)
print(f"LaTeX robustesse Huber : {_path_rob_tex}")

#%% ROBUSTESSE — EXCLUSION DE L'OBSERVATION INFLUENTE (2009)
###############################################################################
# Re-estimation de MODEL_LOG_PIB_DN_PH sans 2009 (observation flaggée par
# l'analyse d'influence — Cook's distance et DFFITS au-dessus des seuils) pour :
#   - vérifier la stabilité des coefficients
#   - tester si le RESET passe sans cette observation atypique
###############################################################################

# Reconstruire y et X à partir du modèle original, puis filtrer sur l'index temporel
_annees_plein = DN_DONNEES_NUNAVUT_2005_2024.loc[
    DN_DONNEES_NUNAVUT_2005_2024.index.isin(data_model.index), "Annee"
]
_mask_no_outlier = ~_annees_plein.isin([2009])
_y_rob = y_clean.loc[_mask_no_outlier.index[_mask_no_outlier]]
_X_rob = X_clean.loc[_mask_no_outlier.index[_mask_no_outlier]]

MODEL_LOG_PIB_DN_PH_ROB = sm.OLS(_y_rob, _X_rob).fit(
    cov_type="HAC", cov_kwds={"maxlags": 2}
)

print("\n" + "="*80)
print("ROBUSTESSE — MCO (Log-Log, phases) SANS 2009")
print("="*80)
print(MODEL_LOG_PIB_DN_PH_ROB.summary())
print(f"N plein échantillon : {int(MODEL_LOG_PIB_DN_PH.nobs)}  |  "
      f"N sans 2009 : {int(MODEL_LOG_PIB_DN_PH_ROB.nobs)}")

# RESET de Ramsey sur le modèle sans 2009
try:
    _reset_rob = linear_reset(MODEL_LOG_PIB_DN_PH_ROB, power=2, use_f=True)
    print(f"\nRESET Ramsey (sans 2009) : F = {_reset_rob.statistic:.4f}  "
          f"p-valeur = {_reset_rob.pvalue:.4f}")
    _dec = "Rejet H0 (spécification douteuse)" if _reset_rob.pvalue < 0.05 \
           else "Non-rejet H0 (spécification OK)"
    print(f"Décision : {_dec}")
except Exception as _e:
    print(f"RESET (sans 2009) : échec ({_e})")

# RESET robuste (Wald-HAC sur ŷ²) sur le modèle sans 2009 — même contournement
# que dans la section TESTS DIAGNOSTIQUES (linear_reset+HAC bogué en 0.14.x).
try:
    _X_aug_rob = pd.DataFrame(MODEL_LOG_PIB_DN_PH_ROB.model.exog,
                              columns=MODEL_LOG_PIB_DN_PH_ROB.model.exog_names)
    _X_aug_rob["fitted_sq"] = np.asarray(MODEL_LOG_PIB_DN_PH_ROB.fittedvalues) ** 2
    _m_aug_rob = sm.OLS(np.asarray(MODEL_LOG_PIB_DN_PH_ROB.model.endog),
                        _X_aug_rob).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    _wald_rob = _m_aug_rob.wald_test("fitted_sq = 0", use_f=True, scalar=True)
    print(f"RESET robuste Wald-HAC (sans 2009) : F = {float(_wald_rob.statistic):.4f}  "
          f"p-valeur = {float(_wald_rob.pvalue):.4f}")
    _dec_rob = "Rejet H0 (spécification douteuse)" if float(_wald_rob.pvalue) < 0.05 \
               else "Non-rejet H0 (spécification OK)"
    print(f"Décision : {_dec_rob}")
except Exception as _e:
    print(f"RESET robuste (sans 2009) : échec ({_e})")

# Tableau stargazer — plein vs sans 2009
stargazer_rob = Stargazer([MODEL_LOG_PIB_DN_PH, MODEL_LOG_PIB_DN_PH_ROB])
stargazer_rob.title("Robustesse -- MCO avec et sans l'observation influente (2009)")
stargazer_rob.custom_columns(
    ["Échantillon complet", "Sans 2009"],
    [1, 1]
)
stargazer_rob.rename_covariates(_LIB_COV_REG)        # libellés du tableau MCO
stargazer_rob.covariate_order([
    "const", "Log_VIIRS_SUM_RESAMPL",
    "n_mines_exploration", "n_mines_production",
])
stargazer_rob.dependent_variable_name("ln(PIB)")
_lags_rob = int(MODEL_LOG_PIB_DN_PH_ROB.cov_kwds['maxlags'])
stargazer_rob.add_custom_notes([
    (f"Erreurs-types HAC (Newey-West, {_lags_hac} retards) entre parenthèses."
     if _lags_rob == _lags_hac else
     f"Erreurs-types HAC entre parenthèses (Newey-West, {_lags_hac} retards en colonne (1), "
     f"{_lags_rob} en colonne (2))."),
    "DN : luminosité nocturne du territoire ; Projets non prod. et Mines prod. : nombres de "
    "projets non producteurs et de mines en production (éq.~\\eqref{eq:ols_loglog}).",
])

# Export HTML
_path_rob_html = os.path.join(tab_dir, "robustesse_modeles.html")
with open(_path_rob_html, "w", encoding="utf-8") as f:
    f.write(stargazer_rob.render_html())
print(f"HTML robustesse enregistré : {_path_rob_html}")

# Export LaTeX ajusté en \footnotesize
_path_rob_tex = os.path.join(tab_dir, "robustesse_modeles.tex")
_latex_rob = stargazer_rob.render_latex()
_latex_rob = _notes_stargazer_sous_tableau(_latex_rob)
_latex_rob = _franciser_stargazer(_latex_rob)
_latex_rob = _latex_rob.replace(
    r'\begin{tabular}',
    r'\footnotesize' + '\n' + r'\begin{tabular}'
)
_latex_rob = _latex_rob.replace(
    r'\end{tabular}',
    r'\end{tabular}'
)
# Injection du label pour permettre les renvois \ref{} dans Overleaf
_latex_rob = _latex_rob.replace(
    r'\end{table}',
    r'  \label{tab:robustesse_modeles}' + '\n' + r'\end{table}'
)
with open(_path_rob_tex, "w", encoding="utf-8") as f:
    f.write(_latex_rob)
print(f"LaTeX robustesse enregistré : {_path_rob_tex}")

#%% ROBUSTESSE — ÉCART ENTRE CLÉS D'ALLOCATION (« BIAIS » DE LA CLÉ LUMINEUSE) PAR TYPE D'EXPLOITATION ET PAR PHASE
################################################################################
# QUANTIFICATION DE L'ÉCART ENTRE LA CLÉ LUMINEUSE (DN^β) ET DES CLÉS DE
# RÉFÉRENCE NON SATELLITAIRES, PAR TYPE D'EXPLOITATION (ciel ouvert /
# souterraine / mixte) ET PAR PHASE (exploration, construction, production,
# suspension).
#
# Le chapitre 3 pose l'hypothèse qu'une mine souterraine émet moins de lumière
# par unité d'activité qu'une mine à ciel ouvert, de sorte que la clé lumineuse
# sous-allouerait le SAMP (et la VAOA) aux mines souterraines. Cette section
# chiffre l'hypothèse en comparant, cellule (mine, année) par cellule et À
# PÉRIMÈTRE IDENTIQUE, la part lumineuse S_DN à des parts de référence :
#
#   Arène 1 — clé SAMP (5 mines, toutes phases) :
#       S_DN  = Share_SAM_DN_*   (DN^β sur les 5 mines, β = beta_DN)
#       réf.  = part des effectifs (emploi)   ; réf. 2 = part des DI (clé StatCan)
#   Arène 2 — clé VAOA (mines d'or productrices, années à ≥ 2 productrices) :
#       S_DN  = Share_VAOA_DN_*  (DN^β sur les productrices)
#       réf.  = part des onces produites      ; réf. 2 = part des effectifs
#
# Le mot « biais » suppose une référence sans biais, ce qui n'est vrai d'aucune
# clé : les sorties parlent donc d'« écart entre clés » ; la référence onces
# n'est un étalon de la VAOA que si la valeur ajoutée par once est identique
# entre mines, la référence effectifs que si le soutien par salarié l'est.
#
# Indicateurs par cellule : écart de part e = 100·(S_DN − S_ref) [pp] ;
# équivalent monétaire m = (S_DN − S_ref)·Agrégat_t [M$ 2017]. Par groupe
# type × phase et par mine : moyennes, écart relatif 100·(S̄_DN / S̄_ref − 1),
# IC 90 % par bootstrap circulaire en blocs d'ANNÉES (les parts d'une même
# année sont liées par Σ = 1 ; avec 5 mines, un tirage de mines serait
# dégénéré). L'IC ne reflète que la variabilité interannuelle à mines fixées.
#
# LIMITE D'IDENTIFICATION : le type est une caractéristique quasi fixe de la
# mine (seule Meadowbank change, 2022+). L'effet « type » et l'effet « mine »
# ne sont donc pas séparables : aucune régression n'est tentée, les groupes à
# une seule mine sont marqués « † », le détail par mine est publié pour tout
# groupe à plusieurs mines et un jackknife par mine figure dans l'Excel.
#
# Cellules exclues de l'estimation (conservées dans l'Excel avec drapeaux) :
# années DMSP (2009-2011, plancher de conversion), année 2012 pour la
# référence emploi (effectifs codés 0 pour quatre mines dans EMPLOI_MINE.xlsx :
# Meadowbank = 100 % des effectifs), cellules sans aucune activité observable
# (S_DN = S_ref = 0), 2024 (emploi manquant, DI neutralisées).
#
# Second tableau (« bilan », modèle Luminosité COMPLET) : l'écart au modèle
# StatCan est EXACTEMENT la somme des deux effets de clé (SAMP : DN^β vs DI ;
# VAOA : DN^β vs onces) puisque les deux modèles ont la même structure ;
# l'écart au modèle Emploi reflète surtout la structure de ce dernier (valeur
# ajoutée par salarié uniforme, y compris en construction).
#
# Sorties : biais_cle_lumineuse_type_phase.tex, biais_cle_lumineuse_bilan_mine.tex,
#           biais_cle_lumineuse_type_phase.xlsx, biais_cle_lumineuse_ecarts_annuels.png,
#           biais_cle_lumineuse_synthese.png.
################################################################################

print("\n" + "=" * 78)
print("  ÉCART ENTRE CLÉS — CLÉ LUMINEUSE PAR TYPE D'EXPLOITATION × PHASE")
print("=" * 78)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Paramètres et calendrier type × phase (À VALIDER PAR L'AUTEUR — modifier ici)
# ─────────────────────────────────────────────────────────────────────────────
# Types  : 'ciel_ouvert' | 'souterraine' | 'mixte'
# Phases : 'exploration' | 'construction' | 'production' | 'suspension'
# Chaque tuple : (phase, année_début, année_fin_incluse ou None = 2024, type).
# Règle de classement retenue : « mixte » dès qu'une seconde méthode
# d'extraction alimente l'usine de façon régulière (Meadowbank : Amaruq
# souterrain, 2022) ; Meliadine reste « souterraine » (fosses secondaires
# minoritaires) — la variante « Meliadine mixte dès 2020 » est calculée en
# sensibilité car elle décide du signe du groupe souterrain (voir note).
# Dates de production : Meadowbank 2010, Baffinland 2014 (IPB_T > 0, comme
# l'indicateur Prod_BAF du modèle Luminosité), Hope Bay 2017, Meliadine 2019,
# Goose 2025.
CALENDRIER_TYPE_PHASE = {
    'Mine_Meadowbank': [
        ('exploration',  2000, 2007, 'ciel_ouvert'),
        ('construction', 2008, 2009, 'ciel_ouvert'),
        ('production',   2010, 2021, 'ciel_ouvert'),
        ('production',   2022, None, 'mixte'),         # Amaruq souterrain
    ],
    'Mine_Meliadine': [
        ('exploration',  2009, 2016, 'souterraine'),
        ('construction', 2017, 2018, 'souterraine'),
        ('production',   2019, None, 'souterraine'),   # fosses secondaires dès ~2020 (cf. VARIANTE_MELIADINE_MIXTE)
    ],
    'Mine_Hope_Bay': [
        ('exploration',  2008, 2011, 'souterraine'),
        ('suspension',   2012, 2012, 'souterraine'),   # site fermé (DN VIIRS = 0)
        ('construction', 2013, 2016, 'souterraine'),
        ('production',   2017, 2021, 'souterraine'),
        ('exploration',  2022, None, 'souterraine'),   # production arrêtée en 2021 ; exploration (Agnico Eagle) depuis 2022
    ],
    'Mine_Baffinland': [
        ('exploration',  2006, 2011, 'ciel_ouvert'),
        ('construction', 2012, 2013, 'ciel_ouvert'),
        ('production',   2014, None, 'ciel_ouvert'),   # extraction 2014, premières expéditions 2015
    ],
    'Mine_Goose': [
        ('exploration',  2009, 2020, 'ciel_ouvert'),
        ('construction', 2021, 2024, 'ciel_ouvert'),   # production 2025 (mixte prévue), hors fenêtre
    ],
}
VARIANTE_MELIADINE_MIXTE = False   # True : Meliadine 'mixte' à partir de 2020 (sensibilité, Excel seulement)
ANNEE_MIN_BIAIS   = 2009           # début de l'emploi par mine
ANNEE_MAX_BIAIS   = 2023           # 2024 exclue : emploi NaN, DI 2024 neutralisées, VAOA/SAMP interpolés
ANNEE_VIIRS_BIAIS = 2012           # DN < 2012 = conversion DMSP (plancher ≈ 0,035)
EXCLURE_DMSP_BIAIS = True          # cellules 2009-2011 hors estimation (gardées dans l'Excel, drapeau DMSP)
# ANNEES_EMPLOI_INCOMPLET : défini avant l'export LaTeX des tableaux de PIB par mine (note Emploi)
SEUIL_PART_LOGRATIO = 0.005        # log-ratio (Excel seulement) calculé si S_DN et S_ref > 0,5 %
B_BOOT_BIAIS, L_BLOC_BIAIS, SEED_BIAIS, ALPHA_IC_BIAIS = 2000, 3, 20260920, 0.10   # IC 90 %
N_MIN_IC_BIAIS = 4                 # IC affiché si n cellules ≥ 4 et ≥ 3 années distinctes

_TYPE_LBL  = {'ciel_ouvert': 'Ciel ouvert', 'souterraine': 'Souterraine', 'mixte': 'Mixte'}
_TYPE_ADJ  = {'Ciel ouvert': 'à ciel ouvert', 'Souterraine': 'souterraines', 'Mixte': 'mixtes'}
_PHASE_LBL = {'exploration': 'Exploration', 'construction': 'Construction',
              'production': 'Production', 'suspension': 'Suspension'}
_PHASE_ORD = ['exploration', 'construction', 'production', 'suspension']
_TYPE_ORD  = ['ciel_ouvert', 'souterraine', 'mixte']
_SUF_B  = {'Mine_Meadowbank': 'MBK', 'Mine_Meliadine': 'MEL', 'Mine_Hope_Bay': 'HB',
           'Mine_Baffinland': 'BAF', 'Mine_Goose': 'BR'}
_EMPL_B = {'Mine_Meadowbank': 'Total_Empl_MK', 'Mine_Meliadine': 'Total_Empl_MEL',
           'Mine_Hope_Bay': 'Total_Empl_HB', 'Mine_Baffinland': 'Total_Empl_MR',
           'Mine_Goose': 'Total_Empl_BR'}
_ONCES_B = {'Mine_Meadowbank': 'GPMB_O', 'Mine_Meliadine': 'GPM_O', 'Mine_Hope_Bay': 'GPHB_O'}
_MINES_B = list(_SUF_B)

# Vérification des colonnes utilisées
for _c in ['Annee', 'SAMP_EN', 'VAOA_EN'] + [f'Share_SAM_DN_{s}' for s in _SUF_B.values()] \
        + [f'Share_VAOA_DN_{_SUF_B[m]}' for m in _ONCES_B] + list(_ONCES_B.values()):
    assert _c in TABLE_DN_VAOA_SAM.columns, f"écart entre clés : colonne absente de TABLE_DN_VAOA_SAM : {_c}"
for _c in ['Annee'] + list(_EMPL_B.values()):
    assert _c in POPULATION_DN_PIB_2009_2024.columns, f"écart entre clés : colonne absente de POPULATION_DN_PIB_2009_2024 : {_c}"
for _c in [f'Share_SAM_{s}' for s in _SUF_B.values()] + ['SAMP_EN']:
    assert _c in TABLE_DN_SAM.columns, f"écart entre clés : colonne absente de TABLE_DN_SAM : {_c}"
for _m in _MINES_B:
    assert _m in TABLE_DN_MINE_SUM.columns, f"écart entre clés : {_m} absent de TABLE_DN_MINE_SUM"


def _calendrier_tp(mine, annee, meliadine_mixte=False):
    """Retourne (phase, type) de la mine pour l'année ; (None, None) hors calendrier."""
    for phase, deb, fin, typ in CALENDRIER_TYPE_PHASE.get(mine, []):
        fin_eff = 2024 if fin is None else fin
        if deb <= annee <= fin_eff:
            if meliadine_mixte and mine == 'Mine_Meliadine' and annee >= 2020:
                typ = 'mixte'
            return phase, typ
    return None, None


# Contrôle : aucune année couverte deux fois
for _m, _per in CALENDRIER_TYPE_PHASE.items():
    _vus = {}
    for _ph, _d, _f, _t in _per:
        for _a in range(_d, (2024 if _f is None else _f) + 1):
            assert _a not in _vus, f"CALENDRIER_TYPE_PHASE : {_m} {_a} couverte deux fois"
            _vus[_a] = _ph
# Divergences avec le calendrier grossier PHASES_MINES (information seulement)
_cle_phases = {'Mine_Meadowbank': 'Meadowbank', 'Mine_Meliadine': 'Meliadine', 'Mine_Hope_Bay': 'Hope Bay',
               'Mine_Baffinland': 'Baffinland', 'Mine_Goose': 'Goose (Back River)'}
_div = []
for _m, _k in _cle_phases.items():
    for _p in PHASES_MINES.get(_k, []):
        if _p['phase'] == 'production' and _p['debut'] <= 2024:
            _ph_new, _ = _calendrier_tp(_m, _p['debut'])
            if _ph_new != 'production':
                _div.append(f"{mines_labels[_m]} : production dès {_p['debut']} (PHASES_MINES) "
                            f"vs « {_ph_new or 'non couverte'} » (CALENDRIER_TYPE_PHASE)")
if _div:
    print("  ℹ Divergences PHASES_MINES / CALENDRIER_TYPE_PHASE (à trancher par l'auteur) :")
    for _d in _div:
        print("     -", _d)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Panels mine × année
# ─────────────────────────────────────────────────────────────────────────────
_dn_b = TABLE_DN_MINE_SUM.reset_index()[['Annee'] + _MINES_B].copy()
_dn_b[_MINES_B] = _dn_b[_MINES_B].clip(lower=0)
_dn_b = _dn_b.set_index('Annee')
_dvs = TABLE_DN_VAOA_SAM.set_index('Annee')
_dsam = TABLE_DN_SAM.set_index('Annee')
_emp = POPULATION_DN_PIB_2009_2024.set_index('Annee')[list(_EMPL_B.values())].astype(float)
_emp_tot = _emp.sum(axis=1, min_count=1)


def _construire_panels(beta_cle=None, meliadine_mixte=False):
    """Construit les deux arènes. beta_cle=None : parts DN^β déjà calculées dans le
    pipeline (Share_SAM_DN_*, Share_VAOA_DN_*) ; sinon recalcul avec l'exposant donné."""
    rows1, rows2 = [], []
    for an in range(ANNEE_MIN_BIAIS, ANNEE_MAX_BIAIS + 1):
        if an not in _dvs.index or an not in _emp.index or an not in _dn_b.index:
            continue
        dn_an = _dn_b.loc[an, _MINES_B]
        # --- Arène 1 : clé SAMP, 5 mines
        if beta_cle is None:
            s_dn = {m: _dvs.loc[an, f'Share_SAM_DN_{_SUF_B[m]}'] for m in _MINES_B}
        else:
            w = dn_an ** beta_cle
            s_dn = {m: (w[m] / w.sum() if w.sum() > 0 else np.nan) for m in _MINES_B}
        e_tot = _emp_tot.get(an, np.nan)
        for m in _MINES_B:
            ph, ty = _calendrier_tp(m, an, meliadine_mixte)
            empl_m = _emp.loc[an, _EMPL_B[m]]
            s_emp = empl_m / e_tot if pd.notna(e_tot) and e_tot > 0 else np.nan
            s_di = _dsam.loc[an, f'Share_SAM_{_SUF_B[m]}'] if an in _dsam.index else np.nan
            rows1.append({'Annee': an, 'Mine': m, 'Mine_Label': mines_labels[m], 'phase': ph, 'type': ty,
                          'DN': dn_an[m], 'Empl': empl_m,
                          'S_DN': s_dn[m], 'S_ref': s_emp, 'S_ref2': s_di, 'Agg': _dvs.loc[an, 'SAMP_EN'],
                          'DMSP': int(an < ANNEE_VIIRS_BIAIS), 'VIIRS_partiel': int(an == ANNEE_VIIRS_BIAIS),
                          'Emploi_incomplet': int(an in ANNEES_EMPLOI_INCOMPLET),
                          'Empl_zero_DN_positif': int(empl_m == 0 and dn_an[m] > 0)})
        # --- Arène 2 : clé VAOA, productrices d'or (≥ 2 la même année)
        prod = {m: float(_dvs.loc[an, c]) if pd.notna(_dvs.loc[an, c]) else 0.0 for m, c in _ONCES_B.items()}
        producteurs = [m for m, v in prod.items() if v > 0]
        if len(producteurs) >= 2:
            oz_tot = sum(prod[m] for m in producteurs)
            emp_prod = sum(_emp.loc[an, _EMPL_B[m]] for m in producteurs)
            if beta_cle is None:
                s_dn2 = {m: _dvs.loc[an, f'Share_VAOA_DN_{_SUF_B[m]}'] for m in producteurs}
            else:
                w2 = pd.Series({m: dn_an[m] ** beta_cle for m in producteurs})
                s_dn2 = {m: (w2[m] / w2.sum() if w2.sum() > 0 else np.nan) for m in producteurs}
            for m in producteurs:
                ph, ty = _calendrier_tp(m, an, meliadine_mixte)
                rows2.append({'Annee': an, 'Mine': m, 'Mine_Label': mines_labels[m], 'phase': ph, 'type': ty,
                              'DN': dn_an[m], 'Onces': prod[m], 'Empl': _emp.loc[an, _EMPL_B[m]],
                              'S_DN': s_dn2[m], 'S_ref': prod[m] / oz_tot,
                              'S_ref2': (_emp.loc[an, _EMPL_B[m]] / emp_prod if emp_prod > 0 else np.nan),
                              'Agg': _dvs.loc[an, 'VAOA_EN'],
                              'DMSP': int(an < ANNEE_VIIRS_BIAIS), 'VIIRS_partiel': int(an == ANNEE_VIIRS_BIAIS),
                              'Emploi_incomplet': 0, 'Empl_zero_DN_positif': 0})
    p1, p2 = pd.DataFrame(rows1), pd.DataFrame(rows2)
    for p in (p1, p2):
        p['e_pp']  = 100 * (p['S_DN'] - p['S_ref'])
        p['e2_pp'] = 100 * (p['S_DN'] - p['S_ref2'])
        ok = (p['S_DN'] > SEUIL_PART_LOGRATIO) & (p['S_ref'] > SEUIL_PART_LOGRATIO)
        p['logratio'] = np.where(ok, np.log(p['S_DN'] / p['S_ref'].where(ok)), np.nan)
        p['m_MS']  = (p['S_DN'] - p['S_ref']) * p['Agg']
        p['m2_MS'] = (p['S_DN'] - p['S_ref2']) * p['Agg']
        p['Sans_activite'] = ((p['S_DN'] == 0) & (p['S_ref'] == 0)).astype(int)
    return p1, p2


PANEL_SAMP, PANEL_VAOA = _construire_panels()

# Garde-fous : parts sommant à 1 par année (arène 1 : les deux clés ; arène 2 : idem)
for _nom, _p in (('SAMP', PANEL_SAMP), ('VAOA', PANEL_VAOA)):
    _s = _p.groupby('Annee')[['S_DN', 'S_ref']].sum().dropna()
    assert ((_s - 1).abs().max().max() < 1e-6), f"écart entre clés ({_nom}) : parts ne sommant pas à 1"
    assert _p['phase'].notna().all(), f"écart entre clés ({_nom}) : cellules hors calendrier"


def _estimation(p):
    """Cellules retenues pour l'estimation : hors DMSP (si demandé), hors année à
    référence emploi dégénérée (arène SAMP) et hors cellules sans activité observable
    (S_DN = S_ref = 0). Les cellules retirées contribuent 0 (ou une année entière)
    aux sommes : la ligne de contrôle « Toutes mines » reste nulle."""
    ok = (p['DMSP'] == 0) | (not EXCLURE_DMSP_BIAIS)
    ok &= p['Emploi_incomplet'] == 0
    ok &= p['Sans_activite'] == 0
    return p[ok].copy()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Bootstrap par blocs d'années et synthèse par groupe
# ─────────────────────────────────────────────────────────────────────────────
def _longueur_bloc(n_y, L_max=L_BLOC_BIAIS):
    """1 pour moins de 4 années (tirage i.i.d.), 2 de 4 à 8 années, L_max au-delà."""
    return 1 if n_y < 4 else (2 if n_y < 9 else min(L_max, 3))


def _boot_blocs_annees(cells, cols=('e_pp', 'm_MS'), B=B_BOOT_BIAIS, seed=SEED_BIAIS):
    """IC percentile des moyennes de `cols` par bootstrap circulaire en blocs d'années
    observées consécutives. Retourne aussi la longueur de bloc effective."""
    annees = np.sort(cells['Annee'].unique())
    n_y = len(annees)
    if len(cells) < N_MIN_IC_BIAIS or n_y < 3:
        return {c: (np.nan, np.nan) for c in cols} | {'L': np.nan}
    L = _longueur_bloc(n_y)
    rng = np.random.default_rng(seed)
    par_an = {a: cells.loc[cells['Annee'] == a, list(cols)].to_numpy() for a in annees}
    stats = np.empty((B, len(cols)))
    for b in range(B):
        tir = []
        while len(tir) < n_y:
            s = rng.integers(0, n_y)
            tir.extend(annees[(s + k) % n_y] for k in range(L))
        tir = tir[:n_y]
        arr = np.vstack([par_an[a] for a in tir])
        stats[b] = np.nanmean(arr, axis=0)
    lo, hi = 100 * ALPHA_IC_BIAIS / 2, 100 * (1 - ALPHA_IC_BIAIS / 2)
    out = {c: (np.nanpercentile(stats[:, i], lo), np.nanpercentile(stats[:, i], hi)) for i, c in enumerate(cols)}
    out['L'] = L
    return out


def _annees_str(annees, sep='-'):
    """'2012-2016' ou '2012, 2022-2023' (plages compactées)."""
    a = sorted(int(x) for x in set(annees))
    plages, deb, prev = [], a[0], a[0]
    for x in a[1:] + [None]:
        if x is not None and x == prev + 1:
            prev = x
            continue
        plages.append(f"{deb}" if deb == prev else f"{deb}{sep}{prev}")
        if x is not None:
            deb = prev = x
    return ', '.join(plages)


def _resume_groupe(cells, libelle_type, libelle_phase, avec_ic=True):
    n = len(cells)
    if n == 0:
        return None
    lr = cells['logratio'].dropna()
    ic = _boot_blocs_annees(cells) if avec_ic else {'e_pp': (np.nan, np.nan), 'm_MS': (np.nan, np.nan), 'L': np.nan}
    return {
        'Type': libelle_type, 'Phase': libelle_phase, 'n': n,
        'k_mines': cells['Mine'].nunique(), 'Mines': ', '.join(sorted(cells['Mine_Label'].unique())),
        'Annees': _annees_str(cells['Annee']),
        'Part_DN_pct': 100 * cells['S_DN'].mean(), 'Part_ref_pct': 100 * cells['S_ref'].mean(),
        'Ecart_pp': cells['e_pp'].mean(), 'IC_lo_pp': ic['e_pp'][0], 'IC_hi_pp': ic['e_pp'][1],
        'Ecart_rel_pct': (100 * (cells['S_DN'].mean() / cells['S_ref'].mean() - 1)
                          if cells['S_ref'].mean() > 0 else np.nan),
        'Ecart_rel_log_pct': (100 * (np.exp(lr.mean()) - 1) if len(lr) >= 3 else np.nan),
        'M_par_an': cells['m_MS'].mean(), 'IC_lo_M': ic['m_MS'][0], 'IC_hi_M': ic['m_MS'][1],
        'M_cumul': cells['m_MS'].sum(),
        'Ecart_ref2_pp': cells['e2_pp'].mean(), 'n_ref2': int(cells['e2_pp'].notna().sum()),
        'n_annees': int(cells['Annee'].nunique()), 'L_bloc': ic['L'], 'detail': 0,
    }


def _synthese(p, arene, agregats_type=True):
    """Lignes type × phase, chacune suivie de son détail par mine (groupes à ≥ 2 mines),
    puis (option) agrégats par type hors exploration, puis ligne de contrôle."""
    est = _estimation(p)
    lignes = []
    for ty in _TYPE_ORD:
        for ph in _PHASE_ORD:
            c = est[(est['type'] == ty) & (est['phase'] == ph)]
            r = _resume_groupe(c, _TYPE_LBL[ty], _PHASE_LBL[ph])
            if not r:
                continue
            lignes.append(r)
            if c['Mine'].nunique() >= 2:
                for m in sorted(c['Mine'].unique()):
                    rd = _resume_groupe(c[c['Mine'] == m], _TYPE_LBL[ty], f"{_PHASE_LBL[ph]} — {mines_labels[m]}")
                    rd['detail'] = 1
                    lignes.append(rd)
    if agregats_type:
        for ty in _TYPE_ORD:
            c = est[(est['type'] == ty) & (est['phase'] != 'exploration')]
            r = _resume_groupe(c, _TYPE_LBL[ty], 'Hors exploration (voir détail)')
            # un agrégat identique à l'unique ligne de phase du type est redondant
            if r and not any(l['Type'] == r['Type'] and l['n'] == r['n'] and l['k_mines'] == r['k_mines']
                             and not l['detail'] for l in lignes):
                lignes.append(r)
    ctrl = _resume_groupe(est, 'Toutes mines', 'Toutes phases (contrôle)', avec_ic=False)
    df = pd.DataFrame(lignes + ([ctrl] if ctrl else []))
    df.insert(0, 'Arene', arene)
    return df


SYNTH_SAMP = _synthese(PANEL_SAMP, 'SAMP vs emploi')
SYNTH_VAOA = _synthese(PANEL_VAOA, 'VAOA vs onces', agregats_type=False)

# Contrôle d'identité : toutes mines confondues, l'écart moyen est nul par construction
for _s in (SYNTH_SAMP, SYNTH_VAOA):
    _ctrl = _s[_s['Type'] == 'Toutes mines'].iloc[0]
    assert abs(_ctrl['Ecart_pp']) < 1e-6 and abs(_ctrl['M_par_an']) < 1e-6, "écart entre clés : contrôle ≠ 0"

# ─────────────────────────────────────────────────────────────────────────────
# 4. Jackknife par mine et sensibilités (Excel)
# ─────────────────────────────────────────────────────────────────────────────
_jack = []
for _arene, _p in (('SAMP vs emploi', PANEL_SAMP), ('VAOA vs onces', PANEL_VAOA)):
    _est = _estimation(_p)
    for _ty in _TYPE_ORD:
        _g = _est[(_est['type'] == _ty) & (_est['phase'] == 'production')]
        if _g['Mine'].nunique() < 2:
            continue
        for _m in sorted(_g['Mine'].unique()):
            _r = _resume_groupe(_g[_g['Mine'] != _m], _TYPE_LBL[_ty], f"Production — sans {mines_labels[_m]}")
            if _r:
                _r['Arene'] = _arene
                _jack.append(_r)
JACKKNIFE_BIAIS = pd.DataFrame(_jack)

_sens = []
_SCENARIOS = (('β = 1 (parts DN brutes)',           {'beta_cle': 1.0},          EXCLURE_DMSP_BIAIS, ANNEES_EMPLOI_INCOMPLET),
              ('DMSP 2009-2011 inclus',             {},                         False,              ANNEES_EMPLOI_INCOMPLET),
              ('Meliadine mixte dès 2020',          {'meliadine_mixte': True},  EXCLURE_DMSP_BIAIS, ANNEES_EMPLOI_INCOMPLET),
              ('2012 inclus (emploi incomplet)',    {},                         EXCLURE_DMSP_BIAIS, set()))
_save_dmsp, _save_incomplet = EXCLURE_DMSP_BIAIS, ANNEES_EMPLOI_INCOMPLET
try:
    for _lbl, _kw, _dmsp, _incomplet in _SCENARIOS:
        ANNEES_EMPLOI_INCOMPLET = _incomplet
        _p1s, _p2s = _construire_panels(**_kw)
        EXCLURE_DMSP_BIAIS = _dmsp
        for _arene, _ps in (('SAMP vs emploi', _p1s), ('VAOA vs onces', _p2s)):
            _s = _synthese(_ps, _arene, agregats_type=(_arene == 'SAMP vs emploi'))
            _s.insert(0, 'Scenario', _lbl)
            _sens.append(_s)
        EXCLURE_DMSP_BIAIS = _save_dmsp
finally:
    EXCLURE_DMSP_BIAIS, ANNEES_EMPLOI_INCOMPLET = _save_dmsp, _save_incomplet
SENSIBILITES_BIAIS = pd.concat(_sens, ignore_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Bilan en M$ du modèle Luminosité complet (TABLE_COMP) — décomposition par clé
# ─────────────────────────────────────────────────────────────────────────────
_bil = TABLE_COMP[(TABLE_COMP['Annee'] >= ANNEE_MIN_BIAIS) & (TABLE_COMP['Annee'] <= ANNEE_MAX_BIAIS)
                  & TABLE_COMP['Mine'].isin(_MINES_B)][['Annee', 'Mine', 'Mine_Label', 'PIB_DN', 'PIB_Emploi', 'PIB_SC']].copy()
_bil = _bil.dropna(subset=['PIB_DN', 'PIB_Emploi'])
_bil[['phase', 'type']] = _bil.apply(lambda r: pd.Series(_calendrier_tp(r['Mine'], int(r['Annee']))), axis=1)
_bil['DMSP'] = (_bil['Annee'] < ANNEE_VIIRS_BIAIS).astype(int)
_bil['D_EMP'] = _bil['PIB_DN'] - _bil['PIB_Emploi']
_bil['D_SC']  = _bil['PIB_DN'] - _bil['PIB_SC']
# Effets de clé (M$) : SAMP DN^β vs DI (réf. 2 de l'arène 1) et VAOA DN^β vs onces (arène 2)
_bil = _bil.merge(PANEL_SAMP[['Annee', 'Mine', 'm2_MS']].rename(columns={'m2_MS': 'D_CLE_SAMP'}),
                  on=['Annee', 'Mine'], how='left')
_bil = _bil.merge(PANEL_VAOA[['Annee', 'Mine', 'm_MS']].rename(columns={'m_MS': 'D_CLE_VAOA'}),
                  on=['Annee', 'Mine'], how='left')
_bil['D_CLE_VAOA'] = _bil['D_CLE_VAOA'].fillna(0.0)   # pas d'effet VAOA hors productrices d'or
# Identité comptable : Δ vs StatCan = effet clé SAMP + effet clé VAOA (mêmes structures de modèle)
_id = _bil.dropna(subset=['D_SC', 'D_CLE_SAMP'])
_ecart_id = (_id['D_SC'] - _id['D_CLE_SAMP'] - _id['D_CLE_VAOA']).abs().max()
assert _ecart_id < 1e-6, f"écart entre clés : identité Δ StatCan = Σ effets de clé non vérifiée ({_ecart_id:.3g})"
# Périmètre : cellules où au moins un des deux modèles comparés attribue un PIB.
# Les cellules à DN nul mais DI positives (Goose 2013-2017, Hope Bay 2012) sont
# conservées : l'écart y est entièrement un effet de la clé SAMP.
_bil['Sans_activite'] = ((_bil['PIB_DN'] == 0) & (_bil['PIB_SC'].fillna(0) == 0)).astype(int)
_bil_est = _bil[((_bil['DMSP'] == 0) | (not EXCLURE_DMSP_BIAIS)) & (_bil['Sans_activite'] == 0) & _bil['D_SC'].notna()]

_rows_b = []
for _m in _MINES_B:
    for _ph in _PHASE_ORD:
        for _ty in _TYPE_ORD:
            _c = _bil_est[(_bil_est['Mine'] == _m) & (_bil_est['phase'] == _ph) & (_bil_est['type'] == _ty)]
            if len(_c) == 0:
                continue
            _ic = _boot_blocs_annees(_c.rename(columns={'D_SC': 'e_pp', 'D_EMP': 'm_MS'}))
            _c_emp = _c[~_c['Annee'].isin(ANNEES_EMPLOI_INCOMPLET)]
            _rows_b.append({
                'Mine': mines_labels[_m], 'Type': _TYPE_LBL[_ty], 'Phase': _PHASE_LBL[_ph],
                'Annees': _annees_str(_c['Annee']), 'n': len(_c),
                'PIB_DN_moy': _c['PIB_DN'].mean(), 'PIB_SC_moy': _c['PIB_SC'].mean(),
                'D_CLE_SAMP_moy': _c['D_CLE_SAMP'].mean(), 'D_CLE_VAOA_moy': _c['D_CLE_VAOA'].mean(),
                'D_SC_moy': _c['D_SC'].mean(), 'D_SC_lo': _ic['e_pp'][0], 'D_SC_hi': _ic['e_pp'][1],
                'D_SC_pct': (100 * _c['D_SC'].mean() / _c['PIB_SC'].mean()
                             if pd.notna(_c['PIB_SC'].mean()) and _c['PIB_SC'].mean() > 0 else np.nan),
                'n_SC': int(_c['D_SC'].notna().sum()),
                'PIB_Emploi_moy': _c_emp['PIB_Emploi'].mean(), 'D_EMP_moy': _c_emp['D_EMP'].mean(),
                'D_EMP_pct': (100 * _c_emp['D_EMP'].mean() / _c_emp['PIB_Emploi'].mean()
                              if len(_c_emp) and _c_emp['PIB_Emploi'].mean() > 0 else np.nan),
                'n_EMP': len(_c_emp),
            })
for _ty in _TYPE_ORD:
    _c = _bil_est[(_bil_est['type'] == _ty) & (_bil_est['phase'] != 'exploration')]
    if len(_c) and _c['Mine'].nunique() >= 2:
        _c_emp = _c[~_c['Annee'].isin(ANNEES_EMPLOI_INCOMPLET)]
        _rows_b.append({'Mine': 'Total type', 'Type': _TYPE_LBL[_ty], 'Phase': 'Hors exploration',
                        'Annees': _annees_str(_c['Annee']), 'n': len(_c),
                        'PIB_DN_moy': _c['PIB_DN'].mean(), 'PIB_SC_moy': _c['PIB_SC'].mean(),
                        'D_CLE_SAMP_moy': _c['D_CLE_SAMP'].mean(), 'D_CLE_VAOA_moy': _c['D_CLE_VAOA'].mean(),
                        'D_SC_moy': _c['D_SC'].mean(), 'D_SC_lo': np.nan, 'D_SC_hi': np.nan,
                        'D_SC_pct': 100 * _c['D_SC'].mean() / _c['PIB_SC'].mean(), 'n_SC': int(_c['D_SC'].notna().sum()),
                        'PIB_Emploi_moy': _c_emp['PIB_Emploi'].mean(), 'D_EMP_moy': _c_emp['D_EMP'].mean(),
                        'D_EMP_pct': 100 * _c_emp['D_EMP'].mean() / _c_emp['PIB_Emploi'].mean(), 'n_EMP': len(_c_emp)})
BILAN_BIAIS = pd.DataFrame(_rows_b)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Exports Excel
# ─────────────────────────────────────────────────────────────────────────────
_path_xl_biais = os.path.join(tab_dir, 'biais_cle_lumineuse_type_phase.xlsx')
_cal_rows = [{'Mine': mines_labels[m], 'Phase': ph, 'Debut': d, 'Fin': (2024 if f is None else f), 'Type': t}
             for m, per in CALENDRIER_TYPE_PHASE.items() for ph, d, f, t in per]
_params = pd.DataFrame({
    'Parametre': ['beta_DN', 'ANNEE_MIN_BIAIS', 'ANNEE_MAX_BIAIS', 'ANNEE_VIIRS_BIAIS', 'EXCLURE_DMSP_BIAIS',
                  'ANNEES_EMPLOI_INCOMPLET', 'VARIANTE_MELIADINE_MIXTE', 'SEUIL_PART_LOGRATIO', 'B_BOOT_BIAIS',
                  'L_BLOC_BIAIS (max)', 'regle_L', 'SEED_BIAIS', 'ALPHA_IC_BIAIS', 'N_MIN_IC_BIAIS',
                  'Cellules exclues', 'Note controle'],
    'Valeur': [beta_DN, ANNEE_MIN_BIAIS, ANNEE_MAX_BIAIS, ANNEE_VIIRS_BIAIS, EXCLURE_DMSP_BIAIS,
               ', '.join(str(a) for a in sorted(ANNEES_EMPLOI_INCOMPLET)), VARIANTE_MELIADINE_MIXTE,
               SEUIL_PART_LOGRATIO, B_BOOT_BIAIS, L_BLOC_BIAIS,
               'L = 1 si < 4 années ; 2 de 4 à 8 ; 3 au-delà (blocs circulaires d années observées)',
               SEED_BIAIS, ALPHA_IC_BIAIS, N_MIN_IC_BIAIS,
               'DMSP (si EXCLURE_DMSP_BIAIS), Emploi_incomplet = 1, Sans_activite = 1 (S_DN = S_ref = 0)',
               'Ecart_pp et M_par_an = 0 sur la ligne Toutes mines ; Ecart_rel_log_pct et Ecart_ref2_pp ne le sont pas par construction']})
with pd.ExcelWriter(_path_xl_biais, engine='openpyxl') as _xl:
    pd.DataFrame(_cal_rows).to_excel(_xl, sheet_name='Calendrier', index=False)
    PANEL_SAMP.round(6).to_excel(_xl, sheet_name='Panel_SAMP', index=False)
    PANEL_VAOA.round(6).to_excel(_xl, sheet_name='Panel_VAOA', index=False)
    SYNTH_SAMP.round(3).to_excel(_xl, sheet_name='Synthese_SAMP', index=False)
    SYNTH_VAOA.round(3).to_excel(_xl, sheet_name='Synthese_VAOA', index=False)
    BILAN_BIAIS.round(3).to_excel(_xl, sheet_name='Bilan_mine_phase', index=False)
    JACKKNIFE_BIAIS.round(3).to_excel(_xl, sheet_name='Jackknife_mine', index=False)
    SENSIBILITES_BIAIS.round(3).to_excel(_xl, sheet_name='Sensibilites', index=False)
    _params.to_excel(_xl, sheet_name='Parametres', index=False)
print(f"  ✔ Excel sauvegardé : {_path_xl_biais}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Tableaux LaTeX
# ─────────────────────────────────────────────────────────────────────────────
def _z(x, dec=1):
    """Évite l'affichage « -0 » pour des valeurs nulles à l'arrondi près."""
    return 0.0 if pd.notna(x) and abs(x) < 0.5 * 10 ** (-dec) else x


def _ic_fr(lo, hi, dec=1):
    return '---' if pd.isna(lo) else f"[{_fmt_fr(_z(lo, dec), dec)}\\,;\\,{_fmt_fr(_z(hi, dec), dec)}]"


def _tex_annees(s):
    return str(s).replace('-', '--')


def _ligne_synth(r):
    dag = r'$^{\dagger}$' if r['k_mines'] == 1 and not r.get('detail', 0) else ''
    phase = str(r['Phase']).replace(' — ', ' --- ')
    pref = r'\quad ' if r.get('detail', 0) else ''
    return (f"{pref}{r['Type']} & {pref}{phase}{dag} & {_tex_annees(r['Annees'])} & {int(r['n'])} & {int(r['k_mines'])} & "
            f"{_fmt_fr(r['Part_DN_pct'], 1)} & {_fmt_fr(r['Part_ref_pct'], 1)} & "
            f"{_fmt_fr(_z(r['Ecart_pp']), 1)} & {_ic_fr(r['IC_lo_pp'], r['IC_hi_pp'])} & "
            f"{_fmt_fr(_z(r['Ecart_rel_pct'], 0), 0)} & {_fmt_fr(_z(r['M_par_an']), 1)} & "
            f"{_ic_fr(r['IC_lo_M'], r['IC_hi_M'])} & {_fmt_fr(_z(r['Ecart_ref2_pp']), 1)} \\\\\n")


def _ordre_tex(s):
    """Lignes de groupe (chacune suivie de son détail par mine), contrôle en dernier."""
    return pd.concat([s[s['Type'] != 'Toutes mines'], s[s['Type'] == 'Toutes mines']])


# Éléments dynamiques des notes (aucun chiffre codé en dur)
_est_samp_tex = _estimation(PANEL_SAMP)
_annee_deb_tex = int(min(_est_samp_tex['Annee'].min(), _estimation(PANEL_VAOA)['Annee'].min()))
_ny_ic = pd.concat([SYNTH_SAMP, SYNTH_VAOA])
_ny_ic = _ny_ic.loc[_ny_ic['IC_lo_pp'].notna(), 'n_annees']
_ctrl_ref2 = float(SYNTH_SAMP.loc[SYNTH_SAMP['Type'] == 'Toutes mines', 'Ecart_ref2_pp'].iloc[0])
_constr = _est_samp_tex[(_est_samp_tex['phase'] == 'construction')]
_d_constr = (_constr['e2_pp'] - _constr['e_pp']).dropna()          # écart réf. 2 − écart (vs effectifs)
_sens_mel = SENSIBILITES_BIAIS[(SENSIBILITES_BIAIS['Scenario'] == 'Meliadine mixte dès 2020')
                               & (SENSIBILITES_BIAIS['Arene'] == 'SAMP vs emploi')
                               & (SENSIBILITES_BIAIS['Type'] == 'Souterraine') & (SENSIBILITES_BIAIS['Phase'] == 'Production')
                               & (SENSIBILITES_BIAIS['detail'] == 0)]
_txt_sens_mel = ''
if not _sens_mel.empty:
    _r = _sens_mel.iloc[0]
    _txt_sens_mel = (f"reclasser Meliadine en « mixte » dès 2020 ramène le groupe souterrain en production à "
                     f"{_fmt_fr(_z(_r['Ecart_pp']), 1)}~pp" + (f" {_ic_fr(_r['IC_lo_pp'], _r['IC_hi_pp'])}" if pd.notna(_r['IC_lo_pp']) else '')
                     + " (feuille Sensibilites de l'Excel). ")
_tot_b = (TABLE_COMP[TABLE_COMP['Mine'].isin(_MINES_B) & TABLE_COMP['Annee'].between(ANNEE_MIN_BIAIS, ANNEE_MAX_BIAIS)]
          .groupby('Annee')[['PIB_DN', 'PIB_Emploi']].sum(min_count=1).dropna())
_dev_emp = (_tot_b['PIB_DN'] - _tot_b['PIB_Emploi']).abs()
_an_dev, _val_dev = int(_dev_emp.idxmax()), float(_dev_emp.max())
_pct_dev = 100 * _val_dev / float(_tot_b.loc[_dev_emp.idxmax(), 'PIB_DN'])

_path_tex_biais = os.path.join(tab_dir, 'biais_cle_lumineuse_type_phase.tex')
with open(_path_tex_biais, 'w', encoding='utf-8') as _f:
    # Table ordinaire, placée dans l'annexe B sur une page en paysage (\begin{landscape}) :
    # interligne simple dans le tableau (la classe UQAM impose 1,5 partout), largeur
    # plafonnée à la largeur disponible, note courte pour que tout tienne sur la page.
    _f.write("\\begin{table}[p]\n\\centering\n\\renewcommand{\\baselinestretch}{1}\\footnotesize\n"
             "\\setlength{\\tabcolsep}{3pt}\n")
    _f.write("\\caption{Écart entre la clé lumineuse ($\\mathrm{DN}^{\\beta}$, $\\beta = "
             f"{_fmt_fr(beta_DN, 3)}$) et des clés de référence non satellitaires, par type "
             f"d'exploitation, phase et mine, {_annee_deb_tex}--{ANNEE_MAX_BIAIS}}}\n")
    _f.write("\\label{tab:biais_lum_type_phase}\n")
    _f.write("\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n\\begin{tabular}{llcrrrrrcrrcr}\n\\hline\\hline\n")
    _f.write("Type & Phase & Années & $n$ & Mines & Part DN & Part réf. & Écart & IC 90\\,\\% & Écart rel. "
             "& M\\$/an & IC 90\\,\\% & Écart réf.~2 \\\\\n")
    _f.write(" & & & & & (\\%) & (\\%) & (pp) & (pp) & (\\%) & & (M\\$) & (pp) \\\\\n\\hline\n")
    _f.write("\\multicolumn{13}{l}{\\textit{A. Clé SAMP --- cinq mines ; référence : part des effectifs ; "
             "réf.~2 : part des dépenses d'investissement (DI, clé du modèle StatCan)}} \\\\\n\\hline\n")
    for _, r in _ordre_tex(SYNTH_SAMP).iterrows():
        _f.write(_ligne_synth(r))
    _f.write("\\hline\n\\multicolumn{13}{l}{\\textit{B. Clé VAOA --- mines d'or productrices (années à au moins "
             "deux productrices) ; référence : part des onces ; réf.~2 : part des effectifs}} \\\\\n\\hline\n")
    for _, r in _ordre_tex(SYNTH_VAOA).iterrows():
        _f.write(_ligne_synth(r))
    _f.write("\\hline\\hline\n\\end{tabular}}\n")
    _f.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize\n"
             "\\textit{Note :} Part DN, Part réf. : parts moyennes attribuées par la clé lumineuse et par la référence "
             "sur les $n$ cellules (mine, année) du groupe, hors cellules sans activité observable ; Écart $=$ Part DN "
             "$-$ Part réf. ; Écart rel. $= 100\\,(\\text{Part DN}/\\text{Part réf.} - 1)$ ; M\\$/an : moyenne, sur "
             "les $n$ cellules, de l'écart de l'année multiplié par l'agrégat réparti cette année-là (SAMP ou VAOA, en "
             "millions de dollars de 2017), dont le signe peut donc différer de celui de l'Écart ; "
             f"IC~90\\,\\% : bootstrap circulaire par blocs d'années ({_fmt_fr(B_BOOT_BIAIS, 0)} tirages), non affiché "
             f"si $n < {N_MIN_IC_BIAIS}$ ou si le groupe couvre moins de trois années. Ligne « Toutes mines » : "
             "Écart et M\\$/an nuls par construction. Périodes retenues : section~\\ref{subsec:ecart_cles}.\\par\n"
             "$^{\\dagger}$\\,Groupe formé d'une seule mine.\n"
             "\\end{minipage}\n\\end{table}\n")
print(f"  ✔ LaTeX sauvegardé : {_path_tex_biais}")

# Cellules à DN nul mais PIB StatCan positif (part du SAMP allouée par les DI) :
# l'écart y est entièrement un effet de la clé SAMP ; la note signale leur inclusion.
_dn0_b = _bil_est[(_bil_est['PIB_DN'] == 0) & (_bil_est['PIB_SC'] > 0)]
# Années à effectifs incomplets : exclues du panneau A du tableau précédent mais incluses
# ici (référence DI disponible) ; le Δ vs Emploi est calculé hors de ces années.
_ans_inc = ', '.join(str(a) for a in sorted(ANNEES_EMPLOI_INCOMPLET))
_path_tex_bilan = os.path.join(tab_dir, 'biais_cle_lumineuse_bilan_mine.tex')
with open(_path_tex_bilan, 'w', encoding='utf-8') as _f:
    _f.write("\\begin{table}[htbp]\n\\centering\n\\renewcommand{\\baselinestretch}{1}\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n")
    _f.write("\\caption{Décomposition de l'écart annuel moyen entre les modèles Luminosité et StatCan par effet de clé, "
             "par mine, type d'exploitation et phase (M\\$~CAD~2017)}\n")
    _f.write("\\label{tab:biais_lum_bilan}\n\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n\\begin{tabular}{lllcrrrrrcrr}\n\\hline\\hline\n")
    _f.write("Mine & Type & Phase & Années & $n$ & PIB Lum. & Clé SAMP & Clé VAOA & $\\Delta$ StatCan & IC 90\\,\\% "
             "& $\\Delta$ & $\\Delta$ Emploi \\\\\n")
    _f.write(" & & & & & & (réf. DI) & (réf. onces) & (= somme) & & (\\%) & (réf. effectifs) \\\\\n\\hline\n")
    _sep_total = False
    for _, r in BILAN_BIAIS.iterrows():
        if r['Mine'] == 'Total type' and not _sep_total:
            _f.write("\\hline\n")
            _sep_total = True
        _n_emp = '' if int(r['n_EMP']) in (int(r['n']), 0) else f" ($n = {int(r['n_EMP'])}$)"
        _f.write(f"{r['Mine']} & {r['Type']} & {r['Phase']} & {_tex_annees(r['Annees'])} & {int(r['n'])} & "
                 f"{_fmt_fr(r['PIB_DN_moy'], 1)} & {_fmt_fr(_z(r['D_CLE_SAMP_moy']), 1)} & {_fmt_fr(_z(r['D_CLE_VAOA_moy']), 1)} & "
                 f"{_fmt_fr(_z(r['D_SC_moy']), 1)} & {_ic_fr(r['D_SC_lo'], r['D_SC_hi'], 1)} & {_fmt_fr(_z(r['D_SC_pct'], 0), 0)} & "
                 f"{_fmt_fr(r['D_EMP_moy'], 1)}{_n_emp} \\\\\n")
    _f.write("\\hline\\hline\n\\end{tabular}}\n")
    _f.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize\n"
             "\\textit{Note :} Moyennes annuelles sur les années indiquées. Clé SAMP, Clé VAOA : effets de clé définis "
             "au tableau~\\ref{tab:biais_lum_type_phase} (Écart réf.~2 pour la clé SAMP, panneau B pour la clé VAOA), "
             f"exprimés en M\\$ ; {_ans_inc}"
             + (" et les cellules à DN nul mais à DI positives sont ici incluses" if not _dn0_b.empty
                else f" {'sont' if len(ANNEES_EMPLOI_INCOMPLET) > 1 else 'est'} ici inclus")
             + ", les cellules où les deux modèles donnent un PIB nul exclues. $\\Delta$ : PIB Lum. moins PIB du "
             f"modèle comparé ; $\\Delta$ (\\%) : rapporté au PIB StatCan moyen ; $\\Delta$ Emploi : hors {_ans_inc} "
             "(effectifs incomplets), $n$ réduit entre parenthèses. IC~90\\,\\% : comme au "
             "tableau~\\ref{tab:biais_lum_type_phase}, non calculé pour les totaux par type.\n"
             "\\end{minipage}\n\\end{table}\n")
print(f"  ✔ LaTeX sauvegardé : {_path_tex_bilan}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Figures
# ─────────────────────────────────────────────────────────────────────────────
_MARK_PH = {'exploration': '^', 'construction': 's', 'production': 'o', 'suspension': 'x'}
_C_TYPE  = {'ciel_ouvert': '#5C3D8A', 'souterraine': '#8A4A2C', 'mixte': '#B8860B'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.facecolor': 'white'})

fig_b1, axes_b1 = plt.subplots(2, 1, figsize=(7.5, 7.4), sharex=False)
for ax, p, titre in ((axes_b1[0], PANEL_SAMP, "A. Clé SAMP : part lumineuse $-$ part des effectifs"),
                     (axes_b1[1], PANEL_VAOA, "B. Clé VAOA : part lumineuse $-$ part des onces (productrices d’or)")):
    for m in _MINES_B:
        d = p[(p['Mine'] == m) & (p['Sans_activite'] == 0)].sort_values('Annee')
        if d.empty:
            continue
        col = _COULEURS_MINE.get(mines_labels[m], '#555555')
        # ligne interrompue sur les années sans activité observable (ex. Goose 2012-2017)
        _serie = d.set_index('Annee')['e_pp'].reindex(range(int(d['Annee'].min()), int(d['Annee'].max()) + 1))
        ax.plot(_serie.index, _serie.values, color=col, lw=1.1, alpha=0.8, label=mines_labels[m], zorder=2)
        for ph, mk in _MARK_PH.items():
            dd = d[d['phase'] == ph]
            if dd.empty:
                continue
            excl = (dd['DMSP'] == 1) | (dd['Emploi_incomplet'] == 1)
            ax.scatter(dd.loc[~excl, 'Annee'], dd.loc[~excl, 'e_pp'], marker=mk, color=col, s=28, zorder=3,
                       edgecolor='white' if mk != 'x' else col, linewidth=0.6)
            if excl.any():   # cellules hors estimation : marqueur creux
                ax.scatter(dd.loc[excl, 'Annee'], dd.loc[excl, 'e_pp'], marker=mk, facecolors='none',
                           edgecolors=col, s=28, zorder=3, linewidth=0.9)
    _an_excl = sorted(set(p.loc[(p['DMSP'] == 1) & EXCLURE_DMSP_BIAIS, 'Annee']) | set(p.loc[p['Emploi_incomplet'] == 1, 'Annee']))
    for a in _an_excl:
        ax.axvspan(a - 0.5, a + 0.5, color='#999999', alpha=0.12, hatch='//', lw=0)
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_title(titre, fontsize=10, loc='left')
    ax.set_ylabel('Écart de part (pp)')
    ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#BBBBBB')
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.set_xticks(sorted(p['Annee'].unique()))
    ax.set_xticklabels([str(int(a)) for a in sorted(p['Annee'].unique())], rotation=45, ha='right', fontsize=8)
    if _an_excl:
        ax.text(0.01, 0.97, 'hachures : années hors estimation (DMSP, effectifs incomplets) ; marqueurs creux idem',
                transform=ax.transAxes, fontsize=7, color='#666666', va='top')
_h, _l = axes_b1[0].get_legend_handles_labels()
_hp = [plt.Line2D([], [], color='#444444', marker=mk, ls='', ms=5) for mk in _MARK_PH.values()]
_lp = [_PHASE_LBL[ph] for ph in _MARK_PH]
fig_b1.legend(_h, _l, loc='lower center', ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.035), title='Mine', title_fontsize=8)
fig_b1.legend(_hp, _lp, loc='lower center', ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.005), title='Phase', title_fontsize=8)
plt.tight_layout(rect=[0, 0.09, 1, 1])
_fp_b1 = os.path.join(fig_dir, 'biais_cle_lumineuse_ecarts_annuels.png')
plt.savefig(_fp_b1, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"  ✔ Figure sauvegardée : {_fp_b1}")

# Diagramme à points : écart moyen ± IC 90 % par groupe et par mine
_pts = []
for _s, _arene in ((SYNTH_SAMP, "A. SAMP par rapport à l’emploi"), (SYNTH_VAOA, "B. VAOA par rapport aux onces")):
    for _, r in _ordre_tex(_s).iterrows():
        if r['Type'] == 'Toutes mines':
            continue
        _ty_key = {v: k for k, v in _TYPE_LBL.items()}[r['Type']]
        _lbl = str(r['Phase']).replace('Hors exploration (voir détail)', 'hors exploration')
        _pts.append({'arene': _arene, 'label': f"{r['Type']} · {_lbl}" + (' †' if r['k_mines'] == 1 and not r['detail'] else ''),
                     'e': r['Ecart_pp'], 'lo': r['IC_lo_pp'], 'hi': r['IC_hi_pp'], 'col': _C_TYPE[_ty_key],
                     'detail': int(r['detail'])})
_pts = pd.DataFrame(_pts)
fig_b2, axes_b2 = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True,
                               gridspec_kw={'width_ratios': [1.25, 1]})
_nmax_pts = max(len(_pts[_pts['arene'] == a]) for a in _pts['arene'].unique())
for ax, _arene in zip(axes_b2, ["A. SAMP par rapport à l’emploi", "B. VAOA par rapport aux onces"]):
    d = _pts[_pts['arene'] == _arene].reset_index(drop=True)
    y = _nmax_pts - 1 - np.arange(len(d))          # première ligne en haut, même pas dans les deux panneaux
    for i, r in d.iterrows():
        if pd.notna(r['lo']):
            ax.plot([r['lo'], r['hi']], [y[i], y[i]], color=r['col'], lw=1.6, alpha=0.8)
            ax.scatter(r['e'], y[i], color=r['col'], s=36 if not r['detail'] else 22, zorder=3,
                       edgecolor='white', linewidth=0.6)
        else:   # pas d'IC (n < 4 ou < 3 années) : marqueur creux
            ax.scatter(r['e'], y[i], facecolors='none', edgecolors=r['col'], s=36 if not r['detail'] else 22,
                       zorder=3, linewidth=1.1)
    ax.axvline(0, color='#333333', lw=0.8)
    _xm = np.nanmax(np.abs(d[['e', 'lo', 'hi']].to_numpy(dtype=float))) * 1.15
    ax.set_xlim(-_xm, _xm)
    ax.set_yticks(y)
    ax.set_yticklabels([('   ' + l if dt else l) for l, dt in zip(d['label'], d['detail'])], fontsize=8)
    ax.set_ylim(-0.7, _nmax_pts - 0.3)
    ax.set_xlabel('Écart moyen de part (pp), IC 90 %' + (' ; marqueur creux : sans IC' if ax is axes_b2[0] else ''))
    ax.set_title(_arene, fontsize=10, loc='left')
    ax.xaxis.grid(True, linestyle=':', linewidth=0.6, color='#BBBBBB'); ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
_fp_b2 = os.path.join(fig_dir, 'biais_cle_lumineuse_synthese.png')
plt.savefig(_fp_b2, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
plt.rcdefaults()
print(f"  ✔ Figure sauvegardée : {_fp_b2}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. Phrases citables (groupe + détail par mine)
# ─────────────────────────────────────────────────────────────────────────────
def _phrase(s, typ, ph, arene, ref):
    r = s[(s['Type'] == typ) & (s['Phase'] == ph) & (s['detail'] == 0)]
    if r.empty:
        return
    r = r.iloc[0]
    ic = f"IC 90 % [{r['IC_lo_pp']:.1f} ; {r['IC_hi_pp']:.1f}]" if pd.notna(r['IC_lo_pp']) else "sans IC"
    print(f"  ▶ {arene}, cellules {typ.lower()} × {ph.lower()} ({r['Annees']}, n = {int(r['n'])}, "
          f"mines : {r['Mines']}) : écart moyen de la clé lumineuse par rapport à la clé {ref} = "
          f"{r['Ecart_pp']:+.1f} pp ({ic}), soit {r['M_par_an']:+.1f} M$/an et {r['Ecart_rel_pct']:+.0f} % en relatif.")
    det = s[(s['Type'] == typ) & (s['Phase'].str.startswith(ph + ' — ')) & (s['detail'] == 1)]
    for _, d in det.iterrows():
        icd = f"[{d['IC_lo_pp']:.1f} ; {d['IC_hi_pp']:.1f}]" if pd.notna(d['IC_lo_pp']) else "sans IC"
        print(f"       · {d['Phase'].split(' — ')[1]} : {d['Ecart_pp']:+.1f} pp {icd}, {d['M_par_an']:+.1f} M$/an")


_cols_aff = ['Type', 'Phase', 'Annees', 'n', 'k_mines', 'Part_DN_pct', 'Part_ref_pct', 'Ecart_pp', 'IC_lo_pp',
             'IC_hi_pp', 'Ecart_rel_pct', 'M_par_an', 'Ecart_ref2_pp', 'L_bloc']
print("\n  Synthèse (arène SAMP vs emploi) :")
print(_ordre_tex(SYNTH_SAMP)[_cols_aff].round(1).to_string(index=False))
print("\n  Synthèse (arène VAOA vs onces) :")
print(_ordre_tex(SYNTH_VAOA)[_cols_aff].round(1).to_string(index=False))
print()
_phrase(SYNTH_SAMP, 'Souterraine', 'Production', 'Clé SAMP', 'emploi')
_phrase(SYNTH_SAMP, 'Ciel ouvert', 'Production', 'Clé SAMP', 'emploi')
_phrase(SYNTH_VAOA, 'Souterraine', 'Production', 'Clé VAOA', 'onces')
print("  ℹ Lecture : avec cinq mines dont le type est quasi fixe, l'exercice ne distingue pas un effet du type d'un effet\n"
      "     de la mine ; les écarts se lisent mine par mine (voir Jackknife_mine et Sensibilites dans l'Excel).")
print("\n  ✔ Section « écart entre clés / biais de la clé lumineuse » terminée.")


#%% RÉCONCILIATION ANNUELLE — AGRÉGAT OFFICIEL, SOMME DES MINES, ÉCART RÉSIDUEL
################################################################################
# TABLE DE RÉCONCILIATION ANNUELLE POUR LES TROIS MODÈLES D'ALLOCATION
# (StatCan, Emploi, Luminosité) :
#
#   A_t      = agrégat officiel réparti par le modèle
#              - Emploi    : VAEMP_EN (valeur ajoutée de l'extraction minière et
#                            du soutien, dollars enchaînés de 2017)
#              - StatCan   : VAOA_EN + VAF_EN + SAMP_EN (valeur ajoutée aurifère
#                            + ferrifère + soutien aux activités minières)
#              - Luminosité: VAOA_EN + VAF_EN + SAMP_EN
#   Σ_t      = somme des cinq mines (PIB_Emploi, PIB_SC, PIB_DN de TABLE_COMP)
#   R_t      = A_t − Σ_t  (écart résiduel : part de l'agrégat non allouée)
#
# Le tableau contrôle aussi l'identité comptable VAEMP_EN = VAOA_EN + VAF_EN
# + SAMP_EN (colonne « écart d'identité »), qui n'est pas exacte pour les
# années 2006-2008 (extraction hors or et fer, non ventilée dans VAOA/VAF :
# VAEM nul alors que VAEMP > SAMP ; mine de diamants Jericho) ni pour
# 2023-2024 (séries nominales interpolées séparément, cf. « INTERPOLATION »).
#
# Un résidu non nul a toujours une cause mécanique, décomposée dans l'Excel :
#   - SAMP non alloué : aucune clé disponible (StatCan : pas de DI en
#     2005-2006 et 2024 neutralisée) ;
#   - VAOA non allouée : aucune mine d'or productrice l'année t (VAOA_EN > 0
#     mais aucune once produite) ;
#   - modèle non disponible : Emploi hors 2009-2023 (effectifs manquants).
#
# Sorties : tableau_reconciliation_annuelle.tex / .xlsx ; impression console.
################################################################################

print("\n" + "=" * 78)
print("  RÉCONCILIATION ANNUELLE — AGRÉGAT OFFICIEL vs SOMME DES MINES")
print("=" * 78)

_MINES_R = ['Mine_Meadowbank', 'Mine_Meliadine', 'Mine_Hope_Bay', 'Mine_Baffinland', 'Mine_Goose']
ANNEE_MIN_RECON, ANNEE_MAX_RECON = 2009, 2023   # fenêtre publiée : années où les trois modèles sont estimés
SEUIL_RESIDU_RECON = 0.05      # M$ : en dessous, le résidu est considéré comme nul (arrondis)
SEUIL_IDENTITE_RECON = 0.2     # M$ : arrondi à 0,1 M$ des séries nominales, divisé par IPCAJUSTE (>= 0,8)

for _c in ['VAEMP_EN', 'VAOA_EN', 'VAF_EN', 'SAMP_EN', 'PIB_EN']:
    assert _c in DN_DONNEES_NUNAVUT_2005_2024.columns, f"réconciliation : colonne absente : {_c}"

# 1. Agrégats officiels
_agg = DN_DONNEES_NUNAVUT_2005_2024[['Annee', 'PIB_EN', 'VAEMP_EN', 'VAOA_EN', 'VAF_EN', 'SAMP_EN']].copy()
_agg = _agg[(_agg['Annee'] >= ANNEE_MIN_RECON) & (_agg['Annee'] <= ANNEE_MAX_RECON)]
_agg['A_SC'] = _agg[['VAOA_EN', 'VAF_EN', 'SAMP_EN']].sum(axis=1, min_count=1)   # StatCan et Luminosité
_agg['A_EMP'] = _agg['A_SC']                                                     # Emploi : même agrégat que StatCan, seule la clé diffère
# Contrôle de source (et non plus écart entre deux agrégats répartis) : la série
# officielle VAEMP_EN doit égaler la somme de ses trois composantes.
_agg['Ecart_identite'] = _agg['VAEMP_EN'] - _agg['A_SC']

# 2. Somme des cinq mines par modèle (NaN si le modèle n'a aucune valeur l'année t)
_som = (TABLE_COMP[TABLE_COMP['Mine'].isin(_MINES_R)]
        .groupby('Annee')[['PIB_Emploi', 'PIB_SC', 'PIB_DN']].sum(min_count=1)
        .rename(columns={'PIB_Emploi': 'S_EMP', 'PIB_SC': 'S_SC', 'PIB_DN': 'S_DN'}))
_nmod = (TABLE_COMP[TABLE_COMP['Mine'].isin(_MINES_R)]
         .groupby('Annee')[['PIB_Emploi', 'PIB_SC', 'PIB_DN']].count()
         .rename(columns={'PIB_Emploi': 'n_EMP', 'PIB_SC': 'n_SC', 'PIB_DN': 'n_DN'}))
RECON = _agg.merge(_som, on='Annee', how='left').merge(_nmod, on='Annee', how='left')
RECON['R_EMP'] = RECON['A_EMP'] - RECON['S_EMP']
RECON['R_SC']  = RECON['A_SC']  - RECON['S_SC']
RECON['R_DN']  = RECON['A_SC']  - RECON['S_DN']
for _m, _a in (('EMP', 'A_EMP'), ('SC', 'A_SC'), ('DN', 'A_SC')):
    RECON[f'R_{_m}_pct'] = 100 * RECON[f'R_{_m}'] / RECON[_a].where(RECON[_a] > 0)

# 3. Décomposition des résidus StatCan et Luminosité (SAMP non alloué, VAOA non allouée)
_dsam_r = TABLE_DN_SAM.set_index('Annee')
_dlum_r = TABLE_DN_VAOA_SAM.set_index('Annee')
_dec = []
for _, r in RECON.iterrows():
    an = int(r['Annee'])
    d = {'Annee': an}
    if an in _dsam_r.index:
        d['SC_SAMP_non_alloue'] = r['SAMP_EN'] - _dsam_r.loc[an, ['SAM_MBK', 'SAM_MEL', 'SAM_HB', 'SAM_BAF', 'SAM_BR']].sum()      # NaN = rien d'alloué = 0
        d['SC_VAOA_non_allouee'] = r['VAOA_EN'] - _dsam_r.loc[an, ['VAOA_MBK', 'VAOA_MEL', 'VAOA_HB']].sum()
    if an in _dlum_r.index:
        d['DN_SAMP_non_alloue'] = r['SAMP_EN'] - _dlum_r.loc[an, ['SAM_DN_MBK', 'SAM_DN_MEL', 'SAM_DN_HB', 'SAM_DN_BAF', 'SAM_DN_BR']].sum()
        d['DN_VAOA_non_allouee'] = r['VAOA_EN'] - _dlum_r.loc[an, ['VAOA_DN_MBK', 'VAOA_DN_MEL', 'VAOA_DN_HB']].sum()
    _dec.append(d)
RECON_DECOMP = RECON[['Annee', 'R_SC', 'R_DN']].merge(pd.DataFrame(_dec), on='Annee', how='left')
# Les composantes VAF sont allouées intégralement à Baffinland : le résidu se réduit à SAMP + VAOA non alloués
for _m in ('SC', 'DN'):
    _ok = RECON_DECOMP[f'R_{_m}'].notna() & RECON_DECOMP[f'{_m}_SAMP_non_alloue'].notna()
    _diff = (RECON_DECOMP.loc[_ok, f'R_{_m}'] - RECON_DECOMP.loc[_ok, f'{_m}_SAMP_non_alloue'].fillna(0)
             - RECON_DECOMP.loc[_ok, f'{_m}_VAOA_non_allouee'].fillna(0)).abs()
    assert _diff.max() < 1e-6, f"réconciliation : résidu {_m} ≠ SAMP non alloué + VAOA non allouée ({_diff.max():.3g})"


# Première année où le modèle StatCan est effectivement estimé, relevée sur
# la table de réconciliation plutôt qu'écrite en dur.
_AN_MIN_SC_RECON = int(RECON.loc[RECON['S_SC'].notna(), 'Annee'].min())

def _cause_residu(r, modele):
    """Libellé court de la cause d'un résidu non nul (pour l'Excel et la console)."""
    S = r[f'S_{modele}']
    R = r[f'R_{modele}']
    if pd.isna(S):
        # Avant la borne de la fenêtre, la cause n'est pas l'absence de
        # dépenses d'investissement --- Meadowbank en déclare dès 2007 ---
        # mais le fait que le modèle n'y est pas estimé.
        if modele == 'SC':
            if int(r['Annee']) >= 2024:
                return 'aucune clé DI (SAMP) — année neutralisée'
            if int(r['Annee']) < _AN_MIN_SC_RECON:
                return 'hors fenêtre du modèle StatCan'
            return 'aucune clé DI (SAMP)'
        return {'EMP': 'effectifs non disponibles',
                'DN': 'modèle non disponible'}[modele]
    if pd.isna(R) or abs(R) < SEUIL_RESIDU_RECON:
        return ''
    if modele == 'EMP':
        return 'parts d’effectifs ne sommant pas à 1'
    dd = RECON_DECOMP.set_index('Annee').loc[int(r['Annee'])]
    causes = []
    if abs(dd.get(f'{modele}_SAMP_non_alloue', 0) or 0) >= SEUIL_RESIDU_RECON:
        causes.append('SAMP non alloué (aucune clé)')
    if abs(dd.get(f'{modele}_VAOA_non_allouee', 0) or 0) >= SEUIL_RESIDU_RECON:
        causes.append('VAOA non allouée (aucune productrice d’or)')
    return ' ; '.join(causes) or 'arrondis'


for _m in ('EMP', 'SC', 'DN'):
    RECON[f'Cause_{_m}'] = RECON.apply(lambda r, m=_m: _cause_residu(r, m), axis=1)

# Contrôles : là où un modèle est disponible et toutes ses composantes allouables, le résidu est nul
_chk = RECON[(RECON['n_EMP'] == 5)]
assert (_chk['R_EMP'].abs() < SEUIL_RESIDU_RECON).all(), "réconciliation : le modèle Emploi ne répartit pas VAOA_EN + VAF_EN + SAMP_EN"
assert (RECON.loc[RECON['S_SC'].notna(), 'R_SC'].abs() < SEUIL_RESIDU_RECON).all(), "réconciliation : résidu StatCan non nul"
# Luminosité : résidu nul sauf les années où VAOA_EN > 0 sans aucune productrice d'or (VAOA non allouable)
_sans_prod = RECON['Annee'].isin(RECON_DECOMP.loc[RECON_DECOMP['DN_VAOA_non_allouee'].abs() >= SEUIL_RESIDU_RECON, 'Annee'])
assert (RECON.loc[RECON['S_DN'].notna() & ~_sans_prod, 'R_DN'].abs() < SEUIL_RESIDU_RECON).all(), "réconciliation : résidu Luminosité non nul"

# 4. Console
_cols_aff_r = ['Annee', 'A_EMP', 'S_EMP', 'R_EMP', 'A_SC', 'S_SC', 'R_SC', 'S_DN', 'R_DN', 'Ecart_identite']
_aff_r = RECON[_cols_aff_r].round(2) + 0.0            # + 0.0 : normalise les -0.0
_aff_r['Annee'] = _aff_r['Annee'].astype(int)
print(_aff_r.to_string(index=False))
_nz = RECON[(RECON[['R_EMP', 'R_SC', 'R_DN']].abs() >= SEUIL_RESIDU_RECON).any(axis=1)
            | RECON[['S_EMP', 'S_SC', 'S_DN']].isna().any(axis=1)]
print("\n  Années à résidu non nul ou modèle indisponible :")
for _, r in _nz.iterrows():
    _txt = [f"{lbl} : {r[f'R_{m}']:+.2f} M$ ({r[f'Cause_{m}']})" if pd.notna(r[f'R_{m}'])
            else f"{lbl} : n.d. ({r[f'Cause_{m}']})"
            for m, lbl in (('EMP', 'Emploi'), ('SC', 'StatCan'), ('DN', 'Luminosité'))
            if pd.isna(r[f'R_{m}']) or abs(r[f'R_{m}']) >= SEUIL_RESIDU_RECON]
    print(f"    {int(r['Annee'])} : " + ' | '.join(_txt))

# 5. Excel
_path_xl_recon = os.path.join(tab_dir, 'tableau_reconciliation_annuelle.xlsx')
with pd.ExcelWriter(_path_xl_recon, engine='openpyxl') as _xl:
    RECON.round(4).to_excel(_xl, sheet_name='Reconciliation', index=False)
    RECON_DECOMP.round(4).to_excel(_xl, sheet_name='Decomposition_residus', index=False)
    pd.DataFrame({'Colonne': ['A_EMP', 'A_SC', 'S_*', 'R_*', 'R_*_pct', 'Ecart_identite', 'n_*', 'SEUIL_RESIDU_RECON',
                              'SEUIL_IDENTITE_RECON'],
                  'Definition': ['VAOA_EN + VAF_EN + SAMP_EN (agrégat réparti par le modèle Emploi, identique à A_SC depuis que les trois modèles partagent le même agrégat)',
                                 'VAOA_EN + VAF_EN + SAMP_EN (agrégat réparti par les trois modèles)',
                                 'somme des cinq mines (TABLE_COMP), NaN si le modèle est indisponible',
                                 'A − S (écart résiduel, M$ de 2017)', '100·R/A',
                                 'VAEMP_EN − A_SC (contrôle de cohérence des séries sources : identité VAEMP = VAOA + VAF + SAMP)',
                                 'nombre de mines avec une valeur', f'{SEUIL_RESIDU_RECON} M$',
                                 f'{SEUIL_IDENTITE_RECON} M$ (seuil de signalement de l’écart d’identité dans la note)']}
                 ).to_excel(_xl, sheet_name='Lexique', index=False)
print(f"  ✔ Excel sauvegardé : {_path_xl_recon}")

# 6. LaTeX
_path_tex_recon = os.path.join(tab_dir, 'tableau_reconciliation_annuelle.tex')
_ann_emp = RECON.loc[RECON['S_EMP'].notna(), 'Annee']
_ann_sc = RECON.loc[RECON['S_SC'].notna(), 'Annee']
_ann_dn = RECON.loc[RECON['S_DN'].notna(), 'Annee']
_id_nz = RECON.loc[RECON['Ecart_identite'].abs() >= SEUIL_IDENTITE_RECON, 'Annee'].astype(int).tolist()
with open(_path_tex_recon, 'w', encoding='utf-8') as _f:
    _f.write("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n")
    _f.write("\\caption{Réconciliation annuelle des trois modèles d'allocation : agrégat officiel réparti ($A_t$), "
             "somme des cinq mines ($\\Sigma_t$) et écart résiduel ($R_t = A_t - \\Sigma_t$), "
             f"{ANNEE_MIN_RECON}--{ANNEE_MAX_RECON} (M\\$ CAD de 2017)}}\n")
    _f.write("\\label{tab:reconciliation_annuelle}\n")
    _f.write("\\begin{tabular}{lrrrrrrrrr}\n\\hline\\hline\n")
    _f.write(" & \\multicolumn{3}{c}{Agrégats officiels} & \\multicolumn{2}{c}{Emploi} & "
             "\\multicolumn{2}{c}{StatCan} & \\multicolumn{2}{c}{Luminosité} \\\\\n")
    _f.write("\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n")
    _f.write("Année & VAEMP & VAOA+VAF+SAMP & Écart & $\\Sigma_t$ & $R_t$ & $\\Sigma_t$ & $R_t$ & $\\Sigma_t$ & $R_t$ \\\\\n")
    _f.write(" & (série officielle) & ($A_t$, trois modèles) & d'identité & & & & & & \\\\\n\\hline\n")
    def _c(v, dec=1):
        return '---' if pd.isna(v) else _fmt_fr(0.0 if abs(v) < 0.5 * 10 ** (-dec) else v, dec)
    for _, r in RECON.iterrows():
        _f.write(f"{int(r['Annee'])} & {_c(r['VAEMP_EN'])} & {_c(r['A_SC'])} & {_c(r['Ecart_identite'])} & "
                 f"{_c(r['S_EMP'])} & {_c(r['R_EMP'])} & {_c(r['S_SC'])} & {_c(r['R_SC'])} & "
                 f"{_c(r['S_DN'])} & {_c(r['R_DN'])} \\\\\n")
    # ligne de cumul sur les années où chaque modèle est disponible
    _f.write("\\hline\n")
    _cum = {m: RECON.loc[RECON[f'S_{m}'].notna(), f'R_{m}'].sum() for m in ('EMP', 'SC', 'DN')}
    _f.write(f"\\textbf{{Cumul des résidus}} & & & & & "
             f"{_c(_cum['EMP'])} & & {_c(_cum['SC'])} & & {_c(_cum['DN'])} \\\\\n")
    _f.write("\\hline\\hline\n\\end{tabular}\n")
    # Éléments calculés de la note : clauses écrites seulement si un cas existe sur la
    # période du tableau (écart d'identité ou résidu non nul, modèle non estimé une année).
    _fen_complete = bool(RECON[['S_EMP', 'S_SC', 'S_DN']].notna().all().all())
    _an_res_nz = RECON.loc[(RECON[['R_EMP', 'R_SC', 'R_DN']].abs() >= SEUIL_RESIDU_RECON).any(axis=1),
                           'Annee'].astype(int).tolist()
    _f.write("\\begin{minipage}{\\linewidth}\\setstretch{1}\\vspace{2pt}\\footnotesize\n"
             "\\textit{Note :} Écart d'identité : VAEMP $-$ (VAOA $+$ VAF $+$ SAMP), contrôle de cohérence des "
             "séries sources (section~\\ref{subsec:agregation})"
             + (", non nul en " + _annees_str(_id_nz, sep='--') if _id_nz else "")
             + "."
             + (" Résidus $R_t$ non nuls en " + _annees_str(_an_res_nz, sep='--') + " (causes dans l'Excel)."
                if _an_res_nz else "")
             + ("" if _fen_complete else
                f" « --- » : modèle non estimé cette année-là (Emploi {int(_ann_emp.min())}--{int(_ann_emp.max())}, "
                f"StatCan {int(_ann_sc.min())}--{int(_ann_sc.max())}, Luminosité {int(_ann_dn.min())}--{int(_ann_dn.max())}) ; "
                "la ligne de cumul porte sur les années où chaque modèle est disponible.")
             + "\n\\end{minipage}\n\\end{table}\n")
print(f"  ✔ LaTeX sauvegardé : {_path_tex_recon}")
print("\n  ✔ Section « réconciliation annuelle » terminée.")


#%% NOTES DE TABLEAUX ALIGNÉES SUR LA LARGEUR DU TABLEAU
###############################################################################
# Dernière étape : dans chaque tableau .tex écrit plus haut, le tableau (tabular, ou
# \resizebox qui le contient) est mesuré dans \boitenotetab, et la note placée dessous
# (minipage de largeur \linewidth) prend la largeur mesurée. Avec plusieurs tabular dans un
# même tableau (racines unitaires : panneaux A et B), la note prend la plus grande largeur.
# La grille des poids (longtable) est traitée à son écriture.
###############################################################################
import re as _re_note

def _fin_accolade(_s, _i):
    """_s[_i] == '{' : position de l'accolade fermante correspondante."""
    _d = 0
    for _j in range(_i, len(_s)):
        if _s[_j] in "{}" and _j and _s[_j - 1] == "\\":
            continue
        if _s[_j] == "{":
            _d += 1
        elif _s[_j] == "}":
            _d -= 1
            if _d == 0:
                return _j
    return -1

def _blocs_tableau(_b):
    """Positions (début, fin) des tableaux d'un environnement table : chaque \resizebox qui
    contient un tabular, sinon le tabular lui-même."""
    _rz = []
    for _m in _re_note.finditer(r"\\resizebox\{", _b):
        _e1 = _fin_accolade(_b, _m.end() - 1)
        _k = _b.find("{", _b.find("}", _e1 + 1) + 1)      # {!} puis le contenu
        _e3 = _fin_accolade(_b, _k)
        if _e3 > 0:
            _rz.append((_m.start(), _e3 + 1))
    _spans = []
    for _m in _re_note.finditer(r"\\begin\{tabular\}", _b):
        _dedans = [r for r in _rz if r[0] < _m.start() < r[1]]
        if _dedans:
            _sp = _dedans[0]
        else:
            _sp = (_m.start(), _b.find(r"\end{tabular}", _m.start()) + len(r"\end{tabular}"))
        if _sp not in _spans:
            _spans.append(_sp)
    return _spans

def _aligner_note_sur_tableau(_chemin):
    """Réécrit un .tex de tableau pour que la note ait la largeur du tableau. Renvoie True si modifié."""
    with open(_chemin, encoding="utf-8") as _fh:
        _tex = _fh.read()
    if r"\largeurnotetab" in _tex or r"\begin{minipage}{\linewidth}" not in _tex:
        return False
    _sortie, _pos = [], 0
    for _env in _re_note.finditer(r"\\begin\{table\*?\}(\[[^\]]*\])?(.*?)\\end\{table\*?\}", _tex, _re_note.S):
        _b = _env.group(0)
        _note = _b.rfind(r"\begin{minipage}{\linewidth}")
        _spans = [sp for sp in _blocs_tableau(_b) if sp[1] <= _note]
        if _note < 0 or not _spans:
            continue
        _nb = _b[:_note] + r"\par" + "\n" + _b[_note:].replace(r"\begin{minipage}{\linewidth}",
                                                              r"\begin{minipage}{\largeurnotetab}", 1)
        for _d, _f in sorted(_spans, reverse=True):
            _t = _nb[_d:_f]
            # pas d'espace parasite entre \end{tabular} et la fin du \resizebox (elle élargirait la boîte)
            _t = _re_note.sub(r"\\end\{tabular\}\s+\}", lambda _m: r"\end{tabular}}", _t)
            # tableaux stargazer : pas de ligne vide avant le premier filet ni après le dernier
            _t = _re_note.sub(r"(\\begin\{tabular\}\{.*?\}\n)\\\\\[-1\.8ex\]\\hline", lambda _m: _m.group(1) + r"\hline", _t)
            _t = _re_note.sub(r"\\hline \\\\\[-1\.8ex\]\n\\end\{tabular\}", lambda _m: "\\hline\n\\end{tabular}", _t)
            _nb = (_nb[:_d] + r"\sbox{\boitenotetab}{" + _t + "}%\n"
                   + r"\ifdim\wd\boitenotetab>\largeurnotetab\setlength{\largeurnotetab}{\wd\boitenotetab}\fi"
                   + r"\usebox{\boitenotetab}" + _nb[_f:])
        # pas d'espace entre la note et un \label qui la suit : elle décalerait la note centrée
        _nb = _re_note.sub(r"(\\end\{minipage\})[ \t]*\n(\s*\\label)", lambda _m: _m.group(1) + "%\n" + _m.group(2), _nb)
        _tete = _re_note.match(r"\\begin\{table\*?\}(\[[^\]]*\])?", _nb).end()
        _nb = _nb[:_tete] + "\n" + r"\setlength{\largeurnotetab}{0pt}" + _nb[_tete:]
        _sortie.append(_tex[_pos:_env.start()] + _nb)
        _pos = _env.end()
    if not _sortie:
        return False
    with open(_chemin, "w", encoding="utf-8") as _fh:
        _fh.write(_DEF_NOTE_TAB + "".join(_sortie) + _tex[_pos:])
    return True

def _finitions_tableau(_chemin):
    """Finitions typographiques : pas de coupure dans « cette année-là » (notes), ni dans une
    période ou entre « M$ » et « CAD » (titres) ; doubles filets fins partout."""
    with open(_chemin, encoding="utf-8") as _fh:
        _tex = _fh.read()
    _av = _tex
    _tex = _tex.replace("cette année-là", r"cette~\mbox{année-là}")
    _base = os.path.basename(_chemin)
    # tableaux stargazer : pas de lignes vides à interligne négatif (en-tête trop aéré à interligne 1,5)
    if r"\extracolsep" in _tex:
        _tex = _tex.replace("\\\\[-1.8ex]", "").replace("\\\\\n\\cr \\cline", "\\\\\n\\cline")
    # signes moins typographiques dans les cellules des tableaux (et non des traits d'union)
    def _moins(_m):
        return _re_note.sub(r"(?<!\\)(&|\(|\[|\n|\\,;\\,)([ \t]*)-(?=\d)", lambda _x: _x.group(1) + _x.group(2) + "$-$", _m.group(0))
    _tex = _re_note.sub(r"\\begin\{(tabular|longtable)\}.*?\\end\{\1\}", _moins, _tex, flags=_re_note.S)
    # en-têtes de groupe des tableaux d'ensemble : filets partiels, comme dans les autres tableaux
    _m_grp = _re_note.search(r"\\multicolumn\{3\}\{c\}\{Meadowbank\}.*?\\\\\n", _tex)
    if _m_grp:
        _ncol = _m_grp.group(0).count(r"\multicolumn{3}{c}")
        _cmid = " ".join(r"\cmidrule(lr){%d-%d}" % (3 + 3 * _i, 5 + 3 * _i) for _i in range(_ncol))
        _tex = _tex[:_m_grp.end()] + _cmid + "\n" + _tex[_m_grp.end():]
    # tableaux de biais (interligne 1) : un peu d'air pour que les accents ne touchent pas les filets
    if _base.startswith("biais_cle_lumineuse_"):
        _tex = _tex.replace(r"\renewcommand{\baselinestretch}{1}\footnotesize",
                            r"\renewcommand{\baselinestretch}{1}\footnotesize" + "\n" + r"\setlength{\extrarowheight}{1.5pt}", 1)
    # grille des poids : mentions de suite alignées sur les filets
    if _base == "tableau_grille_poids.tex":
        _tex = (_tex.replace(r"}{l}{\textit{(suite du tableau", r"}{@{}l}{\textit{(suite du tableau")
                .replace(r"}{r}{\textit{(suite à la page", r"}{r@{}}{\textit{(suite à la page"))
    # corps en \footnotesize, comme les autres tableaux de l'annexe A
    if _base in ("tableau_sensibilite_chen.tex", "tableau_validation_externe_StatCan.tex",
                 "tableau_validation_externe_StatCan_total.tex") and r"\footnotesize" + "\n" + r"\caption" not in _tex:
        _tex = _tex.replace("\\centering\n", "\\centering\n\\footnotesize\n", 1)
    # forme fonctionnelle : DN en romain et p en italique, comme dans le texte
    if _base == "tableau_forme_fonctionnelle.tex":
        _tex = (_tex.replace(r"\ln(DN)", r"\ln(\mathrm{DN})").replace(r"_{\ln DN}", r"_{\ln \mathrm{DN}}")
                .replace("(p = ", "($p$ = "))
    if _base == "tests_diagnostiques_modeles_log.tex":
        _tex = _tex.replace(r"Décision (5\%)", r"Décision (5\,\%)")
    if _base == "tableau_sensibilite_chen.tex":
        _tex = _tex.replace(r"\footnotesize \textit{Note :}", r"\footnotesize \rightskip=0pt plus 1.5em\relax \textit{Note :}", 1)
    _sortie, _k = [], 0
    for _m in _re_note.finditer(r"\\caption(\[[^\]]*\])?\{", _tex):
        _e = _fin_accolade(_tex, _m.end() - 1)
        _cap = _tex[_m.end():_e]
        _cap = _re_note.sub(r"(?<!\\mbox\{)(\d{4}--\d{4})", lambda _x: r"\mbox{" + _x.group(1) + "}", _cap)
        # unités : « M$ CAD » et « par an » ne se coupent pas (une unité entièrement insécable
        # repoussait tout le groupe à la ligne suivante et étirait la première ligne du titre)
        for _a, _b in (("M\\$ CAD", "M\\$~CAD"), ("par an)", "par~an)"), ("M\\$~CAD de 2017", "M\\$~CAD 2017"),
                       (" -- ", " --- ")):
            _cap = _cap.replace(_a, _b)
        _cap = _re_note.sub(r"(?<!\.)\.\s*$", "", _cap)      # pas de point final
        _sortie.append(_tex[_k:_m.end()] + _cap)
        _k = _e
    _tex = "".join(_sortie) + _tex[_k:]
    if os.path.basename(_chemin) in ("analyse_influence.tex", "tests_diagnostiques_modeles_log.tex",
                                     "tableau_grille_poids.tex"):
        _tex = (_tex.replace(r"\toprule", r"\hline\hline").replace(r"\midrule", r"\hline")
                .replace(r"\bottomrule", r"\hline\hline"))
    if _tex != _av:
        with open(_chemin, "w", encoding="utf-8") as _fh:
            _fh.write(_tex)
        return True
    return False

_n_fin = sum(_finitions_tableau(_p) for _p in sorted(glob.glob(os.path.join(tab_dir, "*.tex"))))
print(f"\n  ✔ Finitions typographiques des tableaux : {_n_fin} fichiers .tex")
_n_alignes = sum(_aligner_note_sur_tableau(_p) for _p in sorted(glob.glob(os.path.join(tab_dir, "*.tex"))))
print(f"\n  ✔ Notes alignées sur la largeur du tableau : {_n_alignes} fichiers .tex")
