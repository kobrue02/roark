#!/bin/bash
# Render crisp, tightly cropped PNGs in assets/ directly from paper/figures/*.tex
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/assets"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

render_one() {
  local fig="$1"
  local out="$2"
  local width="${3:-16.5cm}"
  cat > "$TMP/${out}.tex" <<EOF
\documentclass[border=10pt]{standalone}
\usepackage{amsmath}
\usepackage{newpxtext,newpxmath}
\usepackage[scaled=0.88]{inconsolata}
\usepackage{xcolor}
\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{
  compat=1.18,
  every axis/.append style={
    axis line style={gray!55, line width=0.45pt},
    tick style={gray!55, line width=0.4pt},
    major grid style={dashed, gray!18, line width=0.35pt},
  },
}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc}
\definecolor{roarknavy}{HTML}{1D3557}
\definecolor{roarkred}{HTML}{C1392B}
\definecolor{roarkteal}{HTML}{2A9D8F}
\definecolor{roarkamber}{HTML}{D97706}
\definecolor{arkslate}{HTML}{5C677D}
\definecolor{rowtint}{HTML}{F2F5F9}
\newcommand{\roark}{\textsc{RoArk}}
\newcommand{\roarklite}{\textsc{RoArk-Lite}}
\newcommand{\roarknolora}{\textsc{RoArk} (${-}\text{LoRA}$)}
\newcommand{\ark}{\textsc{Ark}}
\begin{document}
\begin{minipage}{${width}}
\centering
\input{${ROOT}/paper/figures/${fig}.tex}
\end{minipage}
\end{document}
EOF
  (cd "$TMP" && tectonic -C "${out}.tex" >/dev/null)
  pdftoppm -png -r 260 -singlefile "$TMP/${out}.pdf" "$ROOT/assets/${out}"
  echo "Rendered assets/${out}.png"
}

render_one fig_arch architecture 16.5cm
render_one fig_param_scaling param_scaling 16.5cm
render_one fig_loss_scaling loss_scaling 16.5cm
render_one fig_decode_scaling decode_scaling 16.5cm
