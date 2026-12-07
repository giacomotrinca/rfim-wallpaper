<div align="center">

# RFIM Wallpaper

**Statistical mechanics as desktop art.**

A GPU-accelerated Random Field Ising Model that turns quenched disorder,
Barkhausen avalanches and critical phenomena into fractal wallpapers —
one spin per pixel, at native resolution.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/giacomotrinca/rfim-wallpaper?color=FF7A2F)](https://github.com/giacomotrinca/rfim-wallpaper/releases)

<img src="assets/readme/hero.svg" width="100%" alt="RFIM Wallpaper banner: 'One spin. One pixel.' beside a 64 by 64 spin lattice from the default fumo preset, with domain walls highlighted in orange.">

[Gallery](#gallery) · [Install](#install) · [Quickstart](#quickstart) · [Physics](#the-physics) · [Themes](#color-themes) · [Presets](#presets) · [CLI](#cli-reference) · [Binaries](#prebuilt-binaries)

</div>

## Gallery

Real output. Each preview links to the full-size PNG.

| Critical Ising at T<sub>c</sub> | Barkhausen avalanches |
|:---:|:---:|
| [![Critical Ising at the Curie temperature, purple synthwave theme](examples/synthwave-critical.webp)](examples/synthwave-critical.png) | [![Barkhausen avalanches, green matrix theme](examples/matrix-avalanche.webp)](examples/matrix-avalanche.png) |
| `--preset pulito --colors synthwave` | `--preset braci --colors matrix` |

| Asymmetric islands | Sparse thermal domains |
|:---:|:---:|
| [![Asymmetric islands in a majority sea, cobalt theme](examples/cobalt-islands.webp)](examples/cobalt-islands.png) | [![Sparse thermal domains with fine embers, braci theme](examples/embers-thermal.webp)](examples/embers-thermal.png) |
| `--preset isole --colors cobalt` | `--preset fumo --colors braci` |

| Two themes, clouds mix | Two themes, hard zones |
|:---:|:---:|
| [![Plasma and lime themes blended with smooth organic clouds](examples/plasma-lime-clouds.webp)](examples/plasma-lime-clouds.png) | [![Neon and cobalt themes divided into hard zones](examples/neon-cobalt-zones.webp)](examples/neon-cobalt-zones.png) |
| `--colors plasma,lime --mix clouds` | `--colors neon,cobalt --mix zones` |

## What it is

RFIM Wallpaper simulates an Ising lattice at your screen's resolution, then
renders the spin domains as a wallpaper. There is no texture tiling and no
upscaling: the model itself produces one spin per output pixel, so the domain
walls and avalanche scars you see are the physics, not a filter.

**Pipeline:** sample the quenched field on CPU → relax spins on the GPU with
Metropolis or a T = 0 field ramp → detect domain walls, junctions and avalanche
activity → composite the color, glow and grain into a PNG.

- **One spin = one pixel.** Up to 4K from the built-in presets, or any size via
  `--width`/`--height`.
- **Two models, three dynamics.** Random Field Ising (`rfim`) and
  Edwards–Anderson random-bond Ising (`ea`); finite-T Metropolis and T = 0
  avalanche ramps.
- **17 color themes**, with spatial mixing across two or more palettes.
- **Eight named presets** spanning the phase diagram, from clean critical Ising
  to fragmented chaos and roughened spin-glass walls.
- **Reproducible seeds.** The same seed gives the same image on the same device
  and PyTorch version.
- **GPU throughout.** Relaxation, neighbour sums, wall detection and blur all
  run as CUDA tensors; a CPU fallback is included.
- **Standalone Linux binaries** for CPU, CUDA and ARM, with no Python required.

## Install

Requires Python 3.10+ and PyTorch 2.0+. A CUDA GPU is optional.

```bash
git clone https://github.com/giacomotrinca/rfim-wallpaper.git
cd rfim-wallpaper
python -m venv .venv && source .venv/bin/activate

# Pick the PyTorch wheel that matches your machine:
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA 12.6
# pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only

pip install -e .
```

Verify the device:

```bash
python -c "import torch; print(torch.cuda.is_available())"   # True on CUDA
```

No GPU? Everything still runs on the CPU. Add `--cpu` to force CPU execution
when a GPU is present.

## Quickstart

```bash
rfim-wallpaper                                    # preset fumo, braci theme
rfim-wallpaper --preset pulito --resolution qhd    # critical Ising at 2560×1440
rfim-wallpaper --preset caos                       # strong-disorder avalanche
rfim-wallpaper --model ea --preset vetro           # random-bond ferromagnet
rfim-wallpaper --colors plasma,lime --mix clouds   # two themes, organic blend
rfim-wallpaper --style material --colors aurora    # abstract aurora backdrop
```

Images are written to `~/rfim-wallpaper.png`; override with `--out PATH`.

## The physics

Every image is a lattice of Ising spins `s_i = ±1` with periodic boundaries and
`J = 1`:

```text
H = −J Σ_<ij> s_i s_j  −  Σ_i h_i s_i  −  H_ext Σ_i s_i ,     h_i ~ N(0, Δ)
```

| Model · mode | Dynamics | What you see | Main flags |
|---|---|---|---|
| `rfim` · `thermal` | Finite-temperature Metropolis Monte Carlo on a checkerboard, vectorized over both sublattices. | With `Δ = 0` at `T = T_c ≈ 2.269`, it reproduces the clean 2D Ising critical point. With `Δ > 0`, domain walls become pinned and roughened by Imry–Ma disorder. | `--temperature`, `--disorder`, `--field`, `--sweeps` |
| `rfim` · `avalanche` | `T = 0` field ramp. Spins start all-down; `H_ext` rises in steps and each step relaxes to the unique ground state. | Barkhausen avalanches: bursts of flips with a power-law size distribution, layered into the render as crackle. | `--disorder`, `--ramp-steps`, `--target-m` |
| `ea` · `thermal` | Metropolis Monte Carlo with quenched Gaussian bonds `J_ij = J0 + N(0, σ)`. | `J0 > 0`: a random-bond ferromagnet with disorder-roughened walls. `J0 = 0`: the Edwards–Anderson spin glass, which has no ordered domains in 2D. | `--j0`, `--j-std`, `--temperature`, `--field`, `--sweeps` |

The avalanche dynamics rely on the monotonicity of the ferromagnetic process:
the no-passing (Middleton) theorem guarantees that the fixed point is
independent of update order. Spin glasses are frustrated, so no such theorem
applies and `--mode avalanche` is rejected for `--model ea`.

## Color themes

17 themes ship in [`colors.toml`](rfim_wallpaper/colors.toml). Add your own by
copying an entry and changing the five hex roles.

| Family | Themes |
|---|---|
| Warm | `braci` · `lava` · `solar` · `red` |
| Cool | `abyss` · `blue` · `cobalt` · `cyan` · `neon` · `aurora` |
| Acid | `matrix` · `acid` · `lime` |
| Violet | `plasma` · `synthwave` · `magenta` |
| Neutral | `graphite` |

```bash
rfim-wallpaper --list-colors                    # names, roles and terminal swatches
rfim-wallpaper --colors neon                    # one theme
rfim-wallpaper --colors blue,lime               # blend two palettes
rfim-wallpaper --colors neon,cobalt --mix zones # hard cells instead of a gradient
```

`--mix` controls how multiple palettes share the frame:

| Mode | Look |
|---|---|
| `clouds` *(default)* | smooth, multi-octave organic zones |
| `gradient` | diagonal blend |
| `radial` | center to edges |
| `angular` | sweep around the center |
| `zones` | hard, Voronoi-like cells |

A single `--colors` name ignores `--mix`.

## Presets

Eight recipes in [`presets.toml`](rfim_wallpaper/presets.toml), each targeting a
different visual regime. A preset bundles the model, mode and parameters; any
individual value can still be overridden on the command line.

| Preset | Model · mode | Character |
|---|---|---|
| `pulito` | rfim · thermal | clean Ising at T<sub>c</sub> — scale-invariant critical fractal (~30% walls) |
| `fumo` *(default)* | rfim · thermal | below T<sub>c</sub> — large ordered domains, sparse walls (~5%) |
| `torbido` | rfim · thermal | above T<sub>c</sub> — fine paramagnetic grain, dense walls (~55%) |
| `braci` | rfim · avalanche | coercive field — balanced crackling (~22%) |
| `isole` | rfim · avalanche | asymmetric stop — minority islands in a majority sea |
| `caos` | rfim · avalanche | strong disorder — fragmented, salt-and-pepper chaos (~52%) |
| `vetro` | ea · thermal | random-bond ferromagnet — bold domains with roughened walls |
| `frammento` | ea · thermal | stronger bond disorder — pinned, fragmented walls |

```bash
rfim-wallpaper --list-presets
rfim-wallpaper --preset fumo --disorder 0.5 --sweeps 1000   # override any value
rfim-wallpaper --model ea --preset vetro
```

In avalanche mode, `--target-m` chooses the frame closest to a target
magnetization along the field ramp; the default `0` stops at the coercive
field.

## Rendering styles

- `--style texture` *(default)* — domain walls become glowing filaments,
  junctions become hot spots, and avalanche activity adds a mottled organic
  layer. The Gaussian blur runs on the GPU.
- `--style material` — a static low-frequency aurora backdrop, independent of
  the spin simulation. It uses the first `--colors` theme and ignores the model
  and preset parameters.

## Resolution

| Name | Output |
|---|---|
| `hd` | 1280×720 |
| `fhd` | 1920×1080 |
| `qhd` | 2560×1440 |
| `uhd` | 3840×2160 |
| `native` | query the active Hyprland monitor; fall back to 1920×1080 |

`--width N --height N` overrides the preset, including sizes above 4K. At 4K
the lattice holds 8.3 million spins, so a CUDA GPU is recommended; the CPU path
works but is slower.

## Reproducibility

The quenched disorder — random field, Edwards–Anderson bonds and render grain —
is generated on the CPU from `--seed`, so it is identical across machines for a
given PyTorch version. The Monte Carlo stream uses the device RNG: a given seed
reproduces the same image run-to-run on the same GPU and PyTorch version, while
a different GPU architecture or PyTorch version may produce a different result.

## CLI reference

```text
Sizing    --resolution {hd,fhd,qhd,uhd,native}   output size (1 spin = 1 px)
          --width N  --height N                  free-form size
Model     --model {rfim,ea}                      lattice model (default: rfim)
          --mode {thermal,avalanche}             dynamics (ea: thermal only)
Preset    --preset NAME                          parameter recipe
Physics   --disorder Δ                           quenched-field width
          --temperature T  --field H             thermal dynamics
          --j0 J0  --j-std σ                     Edwards–Anderson bonds (ea)
          --sweeps N  --ramp-steps N  --target-m M
Look      --colors A[,B,...]                     one or more themes
          --mix {clouds,gradient,radial,angular,zones}
          --style {texture,material}
Output    --out PATH  --seed N  --cpu
Info      --list-colors  --list-presets  --version
```

## Prebuilt binaries

Every tagged release ships standalone Linux executables built with PyInstaller;
Python is not required. Download them from
[GitHub Releases](https://github.com/giacomotrinca/rfim-wallpaper/releases),
and verify them against `SHA256SUMS`.

| Artifact | Target |
|---|---|
| `rfim-wallpaper-<ver>-x86_64-cpu` | x86_64 Linux, CPU only (~300 MB) |
| `rfim-wallpaper-<ver>-x86_64-cuda12` | x86_64 Linux + NVIDIA GPU (driver required, split into parts) |
| `rfim-wallpaper-<ver>-aarch64-cpu` | 64-bit ARM Linux, CPU only |

```bash
chmod +x rfim-wallpaper-*-x86_64-cpu
./rfim-wallpaper-*-x86_64-cpu --preset pulito --resolution qhd
```

The CUDA build bundles the CUDA runtime but still needs the NVIDIA driver
(`libcuda.so.1`) on the target machine. Without a GPU it falls back to the CPU.
At about 3.5 GB it is split into `<2 GB` parts because GitHub caps release
assets at 2 GiB; reassemble it before running:

```bash
cat rfim-wallpaper-<ver>-x86_64-cuda12.part* > rfim-wallpaper-cuda12
chmod +x rfim-wallpaper-cuda12
./rfim-wallpaper-cuda12 --preset pulito --resolution qhd
```

## Contributing

Themes and presets are plain TOML: add an entry to
[`colors.toml`](rfim_wallpaper/colors.toml) or
[`presets.toml`](rfim_wallpaper/presets.toml), then check it with
`--list-colors` or `--list-presets`. Bug reports and new parameter regimes are
welcome in the [issue tracker](https://github.com/giacomotrinca/rfim-wallpaper/issues).

## References

1. L. Onsager, "Crystal statistics. I. A two-dimensional model with an
   order-disorder transition," *Phys. Rev.* **65**, 117 (1944).
   [DOI](https://doi.org/10.1103/PhysRev.65.117)
2. Y. Imry and S.-k. Ma, "Random-field instability of the ordered state of
   continuous symmetry," *Phys. Rev. Lett.* **35**, 1399 (1975).
   [DOI](https://doi.org/10.1103/PhysRevLett.35.1399)
3. M. Aizenman and J. Wehr, "Rounding of first-order phase transitions in
   systems with quenched disorder," *Phys. Rev. Lett.* **62**, 2503 (1989).
   [DOI](https://doi.org/10.1103/PhysRevLett.62.2503)
4. A. A. Middleton, "Asymptotic uniqueness of the sliding state for
   charge-density waves," *Phys. Rev. Lett.* **68**, 670 (1992).
   [DOI](https://doi.org/10.1103/PhysRevLett.68.670)
5. J. P. Sethna, K. Dahmen, S. Kartha, J. A. Krumhansl, B. W. Roberts, and
   J. D. Shore, "Hysteresis and hierarchies: Dynamics of disorder-driven
   first-order phase transformations," *Phys. Rev. Lett.* **70**, 3347 (1993).
   [DOI](https://doi.org/10.1103/PhysRevLett.70.3347)
6. O. Perković, K. Dahmen, and J. P. Sethna, "Avalanches, Barkhausen noise,
   and plain old criticality," *Phys. Rev. Lett.* **75**, 4528 (1995).
   [DOI](https://doi.org/10.1103/PhysRevLett.75.4528)
7. J. P. Sethna, K. A. Dahmen, and C. R. Myers, "Crackling noise," *Nature*
   **410**, 242 (2001).
   [DOI](https://doi.org/10.1038/35065675)
8. S. F. Edwards and P. W. Anderson, "Theory of spin glasses," *J. Phys. F:
   Met. Phys.* **5**, 965 (1975).
   [DOI](https://doi.org/10.1088/0305-4608/5/5/017)

## License

[MIT](LICENSE)
