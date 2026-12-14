"""VoltinoLabs design system pro CustomTkinter GUI.

Tokeny jsou převzaté z design systemu VoltinoLabs (synchronizovaného z
Tomasraketak/VoltinoLabs_Web-V2): jediné tmavé téma, téměř neutrální modrošedý
podklad a jediný jantarový akcent, který se používá jako linka a záře, nikdy
jako plná výplň za textem.

Použití:
    import voltino_theme as vl
    vl.apply_theme()                      # před vytvořením okna
    vl.load_fonts()                       # po vytvoření okna (CTk root)
    ctk.CTkButton(..., **vl.button("primary"))
    ctk.CTkLabel(..., font=vl.font("kicker"), text_color=vl.ACCENT_SOFT)

V komponentách nepište hex literály – odkazujte na konstanty tohoto modulu.
"""
from __future__ import annotations

import os
import re
import sys

import customtkinter as ctk

# ---------------------------------------------------------------------------
# Barevné tokeny (color-*)
# ---------------------------------------------------------------------------
BG = "#161826"             # color-bg – podklad okna
BG_RAISED = "#1c1e2b"      # color-bg-raised – zvýšené pásy, panely
SURFACE = "#232532"        # color-surface – karty, pole formulářů, kódové bloky
TEXT = "#e9e9ed"           # color-text – nadpisy a primární text
MUTED = "#b2b6ca"          # color-muted – běžný text, sekundární tlačítka
SUBTLE = "#75798c"         # color-subtle – jen nepodstatná meta (placeholder, časy)
ACCENT = "#f5a51c"         # color-accent – obrys primární akce, aktivní stav, focus
ACCENT_SOFT = "#ffcf7a"    # color-accent-soft – odkazy a kicker
ACCENT_STRONG = "#ffb734"  # color-accent-strong – zdůrazněná čísla
POSITIVE = "#5dd39e"       # color-positive – úspěch (vždy se slovem)
DANGER = "#f2777a"         # color-danger – chyba (vždy se slovem)

_LINE_RGB = "#e9e9ed"      # color-line = rgba(233,233,237,.10), line-strong = .18


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def blend(fg: str, bg: str, alpha: float) -> str:
    """Předpočítá průhlednou barvu (Tk alfa kanál nepodporuje)."""
    f, b = _hex_to_rgb(fg), _hex_to_rgb(bg)
    mixed = (round(fc * alpha + bc * (1 - alpha)) for fc, bc in zip(f, b))
    return "#{:02x}{:02x}{:02x}".format(*mixed)


# Linky – předpočítané nad nejčastějšími podklady
LINE = blend(_LINE_RGB, BG_RAISED, 0.10)
LINE_STRONG = blend(_LINE_RGB, SURFACE, 0.18)

# Tinty akcentu (max. 10–20 % – víc plocha nikdy nedostane)
ACCENT_TINT = blend(ACCENT, SURFACE, 0.12)          # hover primární akce
ACCENT_TINT_BG = blend(ACCENT, BG_RAISED, 0.12)
ACCENT_TINT_STRONG = blend(ACCENT, BG_RAISED, 0.20)  # vybraná záložka
NEUTRAL_HOVER = blend(_LINE_RGB, SURFACE, 0.06)     # hover sekundární akce
DANGER_TINT = blend(DANGER, SURFACE, 0.12)
POSITIVE_TINT = blend(POSITIVE, SURFACE, 0.12)

# Disabled = 45 % opacity
TEXT_DISABLED = blend(MUTED, SURFACE, 0.45)
ACCENT_DISABLED = blend(ACCENT, SURFACE, 0.45)

# Dvojice (light, dark) pro widgety; systém má jen tmavé téma, proto stejné hodnoty.
def _pair(color: str) -> list[str]:
    return [color, color]


# ---------------------------------------------------------------------------
# Typografie
# ---------------------------------------------------------------------------
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
_FONT_FILES = ("Inter-Regular.otf", "Inter-Medium.otf", "Inter-SemiBold.otf")

_family_sans = "Inter"
_family_medium = "Inter"    # Inter Medium, pokud ho Tk vidí jako samostatnou rodinu
_family_semibold = "Inter"
_family_mono = "Consolas" if os.name == "nt" else ("Menlo" if sys.platform == "darwin" else "DejaVu Sans Mono")
_medium_weight = "bold"     # fallback, když není k dispozici řez Medium
_semibold_weight = "bold"
_fonts_ready = False

# role -> (velikost, řez); velikosti jsou desktopové protějšky webových tokenů
_TYPE_SCALE = {
    "app-title": (22, "medium"),     # admin-title
    "section-title": (17, "medium"),  # prose-h3 / card title
    "card-title": (13, "medium"),
    "body": (12, "normal"),
    "ui": (12, "medium"),            # tlačítka, popisky polí
    "ui-lg": (14, "medium"),         # hlavní CTA
    "small": (11, "normal"),
    "small-strong": (11, "medium"),
    "caption": (11, "normal"),
    "kicker": (11, "semibold"),      # VELKÁ PÍSMENA, accent-soft
    "code": (12, "mono"),
    "code-lg": (13, "mono"),
}


def load_fonts() -> None:
    """Načte přibalený Inter (bez instalace do systému) a zjistí dostupné řezy.

    Musí se volat až po vytvoření Tk rootu.
    """
    global _family_sans, _family_medium, _family_semibold, _medium_weight, _semibold_weight, _fonts_ready
    if _fonts_ready:
        return
    for name in _FONT_FILES:
        path = os.path.join(FONT_DIR, name)
        if os.path.isfile(path):
            try:
                ctk.FontManager.load_font(path)
            except Exception:
                pass
    try:
        from tkinter import font as tkfont

        families = set(tkfont.families())
    except Exception:
        families = set()

    if "Inter" in families:
        _family_sans = "Inter"
    else:
        _family_sans = "Segoe UI" if os.name == "nt" else ("SF Pro Text" if sys.platform == "darwin" else "DejaVu Sans")

    if "Inter Medium" in families:
        _family_medium, _medium_weight = "Inter Medium", "normal"
    else:
        _family_medium, _medium_weight = _family_sans, "bold"
    if "Inter SemiBold" in families:
        _family_semibold, _semibold_weight = "Inter SemiBold", "normal"
    else:
        _family_semibold, _semibold_weight = _family_sans, "bold"

    # Výchozí font všech widgetů (CTkFont bez family)
    ctk.ThemeManager.theme["CTkFont"]["family"] = _family_sans
    ctk.ThemeManager.theme["CTkFont"]["size"] = 12
    _fonts_ready = True


def font(role: str = "body", size: int | None = None) -> ctk.CTkFont:
    """Vrátí CTkFont pro typografickou roli design systému."""
    base_size, cut = _TYPE_SCALE.get(role, _TYPE_SCALE["body"])
    size = size or base_size
    if cut == "mono":
        return ctk.CTkFont(family=_family_mono, size=size)
    if cut == "medium":
        return ctk.CTkFont(family=_family_medium, size=size, weight=_medium_weight)
    if cut == "semibold":
        return ctk.CTkFont(family=_family_semibold, size=size, weight=_semibold_weight)
    return ctk.CTkFont(family=_family_sans, size=size)


_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FFFF\u2600-\u2714\u2716-\u27BF\u2B50\u23E9-\u23FA]\uFE0F?[ \u00a0]?|\uFE0F"
)


def strip_emoji(text: str) -> str:
    """Design system nepoužívá emoji – odstraní je z textů, které přichází z enginů."""
    return _EMOJI_RE.sub("", text or "")


def kicker(text: str) -> str:
    """Kicker se píše velkými písmeny; fakta lze řetězit středovou tečkou."""
    return text.upper()


# ---------------------------------------------------------------------------
# Komponenty
# ---------------------------------------------------------------------------
RADIUS_SM = 6
RADIUS_MD = 8
RADIUS_LG = 14


def button(variant: str = "primary", on: str = SURFACE) -> dict:
    """Styl tlačítka. Primární akce jsou obrysové, ne plné.

    variant: primary | secondary | danger | positive | ghost
    on: barva podkladu, na kterém tlačítko leží (kvůli hover tintu)
    """
    if variant == "primary":
        return dict(
            fg_color="transparent",
            hover_color=blend(ACCENT, on, 0.12),
            border_width=1,
            border_color=ACCENT,
            text_color=ACCENT,
            text_color_disabled=ACCENT_DISABLED,
            corner_radius=RADIUS_MD,
        )
    if variant == "danger":
        return dict(
            fg_color="transparent",
            hover_color=blend(DANGER, on, 0.12),
            border_width=1,
            border_color=DANGER,
            text_color=DANGER,
            text_color_disabled=blend(DANGER, on, 0.45),
            corner_radius=RADIUS_MD,
        )
    if variant == "positive":
        return dict(
            fg_color="transparent",
            hover_color=blend(POSITIVE, on, 0.12),
            border_width=1,
            border_color=POSITIVE,
            text_color=POSITIVE,
            text_color_disabled=blend(POSITIVE, on, 0.45),
            corner_radius=RADIUS_MD,
        )
    if variant == "ghost":
        return dict(
            fg_color="transparent",
            hover_color=blend(_LINE_RGB, on, 0.06),
            border_width=0,
            text_color=MUTED,
            text_color_disabled=TEXT_DISABLED,
            corner_radius=RADIUS_SM,
        )
    # secondary
    return dict(
        fg_color="transparent",
        hover_color=blend(_LINE_RGB, on, 0.06),
        border_width=1,
        border_color=blend(_LINE_RGB, on, 0.18),
        text_color=MUTED,
        text_color_disabled=TEXT_DISABLED,
        corner_radius=RADIUS_MD,
    )


def card(level: str = "surface") -> dict:
    """Karta/rámeček: vlasová linka + podklad (elevace na tmavém podkladu)."""
    if level == "raised":
        return dict(fg_color=BG_RAISED, border_width=1, border_color=LINE, corner_radius=RADIUS_LG)
    if level == "note":
        # informační box – podklad surface s jemnou akcentovou linkou
        return dict(fg_color=SURFACE, border_width=1, border_color=blend(ACCENT, SURFACE, 0.35), corner_radius=RADIUS_MD)
    if level == "well":
        # zapuštěné pole (náhledy, log)
        return dict(fg_color=BG, border_width=1, border_color=LINE, corner_radius=RADIUS_MD)
    return dict(fg_color=SURFACE, border_width=1, border_color=LINE_STRONG, corner_radius=RADIUS_MD)


def badge(variant: str = "accent") -> dict:
    """Malý štítek stavu (tint + barevný text)."""
    color = {"accent": ACCENT_SOFT, "positive": POSITIVE, "danger": DANGER}.get(variant, MUTED)
    tint_src = {"accent": ACCENT, "positive": POSITIVE, "danger": DANGER}.get(variant, _LINE_RGB)
    return dict(fg_color=blend(tint_src, BG_RAISED, 0.14), text_color=color, corner_radius=RADIUS_SM)


# ---------------------------------------------------------------------------
# Globální CustomTkinter téma
# ---------------------------------------------------------------------------
def apply_theme() -> None:
    """Nastaví tmavý režim a přepíše výchozí téma CustomTkinter na tokeny VoltinoLabs."""
    ctk.set_appearance_mode("Dark")
    ctk.set_default_color_theme("blue")  # základ struktury, hodnoty přepíšeme
    t = ctk.ThemeManager.theme

    t["CTk"]["fg_color"] = _pair(BG)
    t["CTkToplevel"]["fg_color"] = _pair(BG)
    t["CTkFrame"].update(
        corner_radius=RADIUS_LG,
        border_width=0,
        fg_color=_pair(BG_RAISED),
        top_fg_color=_pair(SURFACE),
        border_color=_pair(LINE),
    )
    # Výchozí tlačítko = sekundární akce; primární se volí explicitně přes button("primary")
    t["CTkButton"].update(
        corner_radius=RADIUS_MD,
        border_width=1,
        fg_color="transparent",
        hover_color=_pair(NEUTRAL_HOVER),
        border_color=_pair(LINE_STRONG),
        text_color=_pair(MUTED),
        text_color_disabled=_pair(TEXT_DISABLED),
    )
    t["CTkLabel"].update(text_color=_pair(TEXT))
    t["CTkEntry"].update(
        corner_radius=RADIUS_SM,
        border_width=1,
        fg_color=_pair(SURFACE),
        border_color=_pair(LINE_STRONG),
        text_color=_pair(TEXT),
        placeholder_text_color=_pair(SUBTLE),
    )
    t["CTkCheckBox"].update(
        corner_radius=4,
        border_width=1,
        fg_color=_pair(ACCENT_TINT_STRONG),
        border_color=_pair(LINE_STRONG),
        hover_color=_pair(ACCENT_TINT),
        checkmark_color=_pair(ACCENT),
        text_color=_pair(TEXT),
        text_color_disabled=_pair(TEXT_DISABLED),
    )
    t["CTkSwitch"].update(
        border_width=3,
        fg_color=_pair(SURFACE),
        progress_color=_pair(blend(ACCENT, SURFACE, 0.55)),
        button_color=_pair(TEXT),
        button_hover_color=_pair("#ffffff"),
        text_color=_pair(TEXT),
        text_color_disabled=_pair(TEXT_DISABLED),
    )
    t["CTkRadioButton"].update(
        border_width_checked=5,
        border_width_unchecked=1,
        fg_color=_pair(ACCENT),
        border_color=_pair(LINE_STRONG),
        hover_color=_pair(ACCENT_TINT_STRONG),
        text_color=_pair(TEXT),
        text_color_disabled=_pair(TEXT_DISABLED),
    )
    t["CTkProgressBar"].update(
        border_width=0,
        fg_color=_pair(SURFACE),
        progress_color=_pair(ACCENT),
        border_color=_pair(LINE),
    )
    t["CTkSlider"].update(
        border_width=6,
        fg_color=_pair(SURFACE),
        progress_color=_pair(blend(ACCENT, SURFACE, 0.55)),
        button_color=_pair(ACCENT),
        button_hover_color=_pair(ACCENT_STRONG),
    )
    t["CTkOptionMenu"].update(
        corner_radius=RADIUS_SM,
        fg_color=_pair(SURFACE),
        button_color=_pair(SURFACE),
        button_hover_color=_pair(NEUTRAL_HOVER),
        text_color=_pair(TEXT),
        text_color_disabled=_pair(TEXT_DISABLED),
    )
    t["CTkComboBox"].update(
        corner_radius=RADIUS_SM,
        border_width=1,
        fg_color=_pair(SURFACE),
        border_color=_pair(LINE_STRONG),
        button_color=_pair(LINE_STRONG),
        button_hover_color=_pair(ACCENT),
        text_color=_pair(TEXT),
        text_color_disabled=_pair(TEXT_DISABLED),
    )
    t["CTkScrollbar"].update(
        fg_color="transparent",
        button_color=_pair(LINE_STRONG),
        button_hover_color=_pair(SUBTLE),
    )
    t["CTkSegmentedButton"].update(
        corner_radius=RADIUS_MD,
        border_width=3,
        fg_color=_pair(BG),
        selected_color=_pair(ACCENT_TINT_STRONG),
        selected_hover_color=_pair(blend(ACCENT, BG_RAISED, 0.26)),
        unselected_color=_pair(BG),
        unselected_hover_color=_pair(SURFACE),
        text_color=_pair(TEXT),
        text_color_disabled=_pair(TEXT_DISABLED),
    )
    t["CTkTextbox"].update(
        corner_radius=RADIUS_SM,
        border_width=1,
        fg_color=_pair(SURFACE),
        border_color=_pair(LINE),
        text_color=_pair(TEXT),
        scrollbar_button_color=_pair(LINE_STRONG),
        scrollbar_button_hover_color=_pair(SUBTLE),
    )
    t["CTkScrollableFrame"].update(label_fg_color=_pair(SURFACE))
    t["DropdownMenu"].update(
        fg_color=_pair(SURFACE),
        hover_color=_pair(ACCENT_TINT),
        text_color=_pair(TEXT),
    )
    # ThemeManager už sloučil CTkFont pro aktuální platformu; finální rodinu doplní load_fonts()
    t["CTkFont"]["family"] = "Inter"
    t["CTkFont"]["size"] = 13
    t["CTkFont"]["weight"] = "normal"
