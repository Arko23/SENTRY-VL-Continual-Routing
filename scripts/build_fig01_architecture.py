#!/usr/bin/env python3
"""Generate modern, colorful, icon-rich SENTRY-VL v2.5 Architecture Figure (Fig 01).

Produces a publication-grade vector SVG and renders a crisp 300-DPI PNG via rsvg-convert.
Zero AI slop, crisp geometric icons, miniature visual illustrations, minimal text.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def build_svg() -> str:
    W, H = 1660, 935
    font = "Adwaita Sans, Fira Sans, DejaVu Sans, sans-serif"

    def pill(
        cx: float,
        cy: float,
        text: str,
        w: float,
        h: float = 24,
        bg: str = "#EFF6FF",
        fg: str = "#1D4ED8",
        border: str = "none",
        fs: float = 11.5,
        fw: str = "700",
    ) -> str:
        x = cx - w / 2
        y = cy - h / 2
        stroke_attr = f'stroke="{border}" stroke-width="1.25"' if border != "none" else ""
        return (
            f"<g>"
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" '
            f'fill="{bg}" {stroke_attr}/>'
            f'<text x="{cx:.1f}" y="{cy + fs*0.36:.1f}" text-anchor="middle" '
            f'font-family="{font}" font-size="{fs}" font-weight="{fw}" fill="{fg}">{text}</text>'
            f"</g>"
        )

    # -----------------------------------------------------------------------
    # 1. Input Image Stream — 4 colorful illustrated photo tiles + '?' OOD bar
    # -----------------------------------------------------------------------
    def input_tiles() -> str:
        parts = []
        # Tile 1: Airplane (top-left)
        parts.append(
            f"""
            <g transform="translate(50, 350)">
              <rect x="0" y="0" width="76" height="72" rx="11" fill="#FFFFFF" filter="url(#softShadowSm)"/>
              <rect x="4" y="4" width="68" height="50" rx="7" fill="url(#skyGrad)"/>
              <circle cx="18" cy="42" r="7" fill="#FFFFFF" opacity="0.72"/>
              <circle cx="26" cy="44" r="6" fill="#FFFFFF" opacity="0.72"/>
              <circle cx="56" cy="18" r="5" fill="#FFFFFF" opacity="0.65"/>
              <circle cx="62" cy="19" r="4" fill="#FFFFFF" opacity="0.65"/>
              <g transform="translate(38,29) rotate(-22)">
                <path d="M-20,0 L16,-2 C20,-2 22,0 16,2 L-20,2 Z" fill="#FFFFFF"/>
                <path d="M-2,0 L-9,-14 L-3,-14 L6,0 Z" fill="#F8FAFC"/>
                <path d="M-2,2 L-9,14 L-3,14 L6,2 Z" fill="#E0F2FE"/>
                <path d="M-16,0 L-22,-7 L-18,-7 L-12,0 Z" fill="#E0F2FE"/>
                <circle cx="11" cy="-0.4" r="1.4" fill="#0284C7"/>
              </g>
              <text x="38" y="66.5" text-anchor="middle" font-family="{font}" font-size="9.5" font-weight="700" fill="#475569">Aircraft</text>
            </g>
            """
        )

        # Tile 2: Flower (top-right)
        parts.append(
            f"""
            <g transform="translate(134, 350)">
              <rect x="0" y="0" width="76" height="72" rx="11" fill="#FFFFFF" filter="url(#softShadowSm)"/>
              <rect x="4" y="4" width="68" height="50" rx="7" fill="url(#blossomBg)"/>
              <path d="M38,34 L38,52" stroke="#16A34A" stroke-width="2.4" stroke-linecap="round"/>
              <path d="M38,46 C31,45 27,41 26,37 C32,37 36,41 38,46 Z" fill="#22C55E"/>
              <path d="M38,48 C45,47 49,43 50,39 C44,39 40,43 38,48 Z" fill="#16A34A"/>
              <g transform="translate(38,25)">
                <ellipse cx="0" cy="-10" rx="5.5" ry="8.5" fill="#F43F5E"/>
                <ellipse cx="0" cy="10" rx="5.5" ry="8.5" fill="#FB7185"/>
                <ellipse cx="-9.5" cy="-4.5" rx="5.5" ry="8.5" transform="rotate(-60 -9.5 -4.5)" fill="#F43F5E"/>
                <ellipse cx="9.5" cy="4.5" rx="5.5" ry="8.5" transform="rotate(-60 9.5 4.5)" fill="#FB7185"/>
                <ellipse cx="9.5" cy="-4.5" rx="5.5" ry="8.5" transform="rotate(60 9.5 -4.5)" fill="#FB7185"/>
                <ellipse cx="-9.5" cy="4.5" rx="5.5" ry="8.5" transform="rotate(60 -9.5 4.5)" fill="#F43F5E"/>
                <circle cx="0" cy="0" r="5.5" fill="#FACC15"/>
                <circle cx="0" cy="0" r="2.6" fill="#F59E0B"/>
              </g>
              <text x="38" y="66.5" text-anchor="middle" font-family="{font}" font-size="9.5" font-weight="700" fill="#475569">Flowers</text>
            </g>
            """
        )

        # Tile 3: Pet / Cat (bottom-left)
        parts.append(
            f"""
            <g transform="translate(50, 434)">
              <rect x="0" y="0" width="76" height="72" rx="11" fill="#FFFFFF" filter="url(#softShadowSm)"/>
              <rect x="4" y="4" width="68" height="50" rx="7" fill="url(#peachBg)"/>
              <g transform="translate(38,31)">
                <polygon points="-14,-6 -16,-19 -4,-13" fill="#EA580C"/>
                <polygon points="14,-6 16,-19 4,-13" fill="#EA580C"/>
                <polygon points="-12,-8 -13.5,-15.5 -6,-12" fill="#FED7AA"/>
                <polygon points="12,-8 13.5,-15.5 6,-12" fill="#FED7AA"/>
                <ellipse cx="0" cy="0" rx="16" ry="13.5" fill="#F97316"/>
                <ellipse cx="0" cy="3.5" rx="10" ry="7.5" fill="#FFEDD5"/>
                <circle cx="-6" cy="-2" r="2.3" fill="#1E293B"/>
                <circle cx="6" cy="-2" r="2.3" fill="#1E293B"/>
                <circle cx="-5.3" cy="-2.7" r="0.8" fill="#FFFFFF"/>
                <circle cx="6.7" cy="-2.7" r="0.8" fill="#FFFFFF"/>
                <polygon points="-2.5,1.5 2.5,1.5 0,4" fill="#E11D48"/>
                <path d="M-3.5,6 Q0,8.5 3.5,6" fill="none" stroke="#9A3412" stroke-width="1.3" stroke-linecap="round"/>
                <line x1="-18" y1="1" x2="-11" y2="2" stroke="#9A3412" stroke-width="1"/>
                <line x1="-18" y1="4.5" x2="-11" y2="4.5" stroke="#9A3412" stroke-width="1"/>
                <line x1="11" y1="2" x2="18" y2="1" stroke="#9A3412" stroke-width="1"/>
                <line x1="11" y1="4.5" x2="18" y2="4.5" stroke="#9A3412" stroke-width="1"/>
              </g>
              <text x="38" y="66.5" text-anchor="middle" font-family="{font}" font-size="9.5" font-weight="700" fill="#475569">Pets</text>
            </g>
            """
        )

        # Tile 4: Satellite Map (bottom-right)
        parts.append(
            f"""
            <g transform="translate(134, 434)">
              <rect x="0" y="0" width="76" height="72" rx="11" fill="#FFFFFF" filter="url(#softShadowSm)"/>
              <clipPath id="satClip"><rect x="4" y="4" width="68" height="50" rx="7"/></clipPath>
              <g clip-path="url(#satClip)">
                <rect x="4" y="4" width="68" height="50" fill="#10B981"/>
                <rect x="4" y="4" width="28" height="24" fill="#34D399"/>
                <rect x="34" y="4" width="38" height="19" fill="#059669"/>
                <rect x="4" y="30" width="24" height="24" fill="#A7F3D0"/>
                <rect x="38" y="29" width="34" height="25" fill="#6EE7B7"/>
                <path d="M22,4 C28,18 46,20 35,34 C28,42 36,48 44,54" fill="none" stroke="#0EA5E9" stroke-width="6.5" stroke-linecap="round"/>
                <line x1="4" y1="27" x2="72" y2="27" stroke="#FEF08A" stroke-width="1.6" opacity="0.85"/>
                <line x1="48" y1="4" x2="48" y2="54" stroke="#FDE047" stroke-width="1.2" opacity="0.7"/>
              </g>
              <text x="38" y="66.5" text-anchor="middle" font-family="{font}" font-size="9.5" font-weight="700" fill="#475569">Satellite</text>
            </g>
            """
        )

        # Bottom compact strip inside Col 1 showing Unseen + OOD '?'
        parts.append(
            f"""
            <g transform="translate(50, 522)">
              <rect x="0" y="0" width="160" height="32" rx="10" fill="#FFF7ED" stroke="#FDBA74" stroke-width="1.3"/>
              <g transform="translate(22, 16)">
                <polygon points="0,-10 10,0 0,10 -10,0" fill="#F43F5E"/>
                <text x="0" y="4" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="800" fill="#FFFFFF">?</text>
              </g>
              <text x="93" y="20" text-anchor="middle" font-family="{font}" font-size="11.2" font-weight="700" fill="#9A3412">+ Unseen &amp; OOD</text>
            </g>
            """
        )
        return "\n".join(parts)

    # -----------------------------------------------------------------------
    # 2. Frozen CLIP ViT-B/16 Card (Col 2: x=266..466, y=282..578)
    # -----------------------------------------------------------------------
    def clip_card() -> str:
        bar_colors = [
            "#3B82F6", "#6366F1", "#8B5CF6", "#A855F7",
            "#EC4899", "#F43F5E", "#F97316", "#F59E0B",
            "#10B981", "#14B8A6", "#06B6D4", "#0284C7",
        ]
        cells = []
        bx0 = 290
        for i, col in enumerate(bar_colors):
            cells.append(
                f'<rect x="{bx0 + i*12.6:.1f}" y="486" width="10.4" height="22" rx="2.5" fill="{col}"/>'
            )
        cells_svg = "\n".join(cells)

        patch_colors = [
            "#60A5FA", "#93C5FD", "#38BDF8",
            "#818CF8", "#A5B4FC", "#34D399",
            "#F472B6", "#FBBF24", "#2DD4BF",
        ]
        patches = []
        px0, py0 = 296, 386
        for idx, pc in enumerate(patch_colors):
            r, c = divmod(idx, 3)
            patches.append(
                f'<rect x="{px0 + c*17}" y="{py0 + r*17}" width="14" height="14" rx="3" fill="{pc}"/>'
            )
        patches_svg = "\n".join(patches)

        return f"""
        <g>
          <rect x="266" y="282" width="200" height="296" rx="18" fill="#FFFFFF" stroke="#6366F1" stroke-width="2" filter="url(#cardShadow)"/>
          <path d="M266,300 Q266,282 284,282 L448,282 Q466,282 466,300 L466,334 L266,334 Z" fill="url(#indigoHeader)"/>
          <!-- Snowflake icon -->
          <g transform="translate(292, 308)" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round">
            <line x1="0" y1="-9" x2="0" y2="9"/>
            <line x1="-8" y1="-4.5" x2="8" y2="4.5"/>
            <line x1="-8" y1="4.5" x2="8" y2="-4.5"/>
            <circle cx="0" cy="0" r="2.2" fill="#FFFFFF" stroke="none"/>
          </g>
          <text x="368" y="313.5" text-anchor="middle" font-family="{font}" font-size="14.5" font-weight="800" fill="#FFFFFF">Frozen CLIP</text>
          <!-- Lock badge -->
          <g transform="translate(441, 308)">
            <circle cx="0" cy="0" r="12" fill="#FFFFFF" opacity="0.22"/>
            <rect x="-5" y="-1" width="10" height="7.5" rx="2" fill="#FFFFFF"/>
            <path d="M-3,-1 L-3,-4 C-3,-6.2 3,-6.2 3,-4 L3,-1" fill="none" stroke="#FFFFFF" stroke-width="1.8"/>
          </g>

          <text x="366" y="362" text-anchor="middle" font-family="{font}" font-size="13.5" font-weight="700" fill="#1E293B">ViT-B/16 Encoder</text>

          <!-- Visual Patch -> Transformer Graphic -->
          <rect x="284" y="376" width="164" height="72" rx="12" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.2"/>
          {patches_svg}
          <path d="M352,412 L367,412" stroke="#6366F1" stroke-width="2.2" marker-end="url(#arrowIndigoSm)"/>
          <rect x="374" y="387" width="60" height="13" rx="4" fill="#C7D2FE" stroke="#6366F1" stroke-width="1"/>
          <rect x="374" y="405" width="60" height="13" rx="4" fill="#A5B4FC" stroke="#4F46E5" stroke-width="1"/>
          <rect x="374" y="423" width="60" height="13" rx="4" fill="#818CF8" stroke="#4338CA" stroke-width="1"/>
          <text x="404" y="414.5" text-anchor="middle" font-family="{font}" font-size="8.5" font-weight="800" fill="#FFFFFF">ViT Layers</text>

          <!-- 512-d Feature Vector Bar -->
          <text x="366" y="476" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="700" fill="#475569">512-d Feature Vector</text>
          {cells_svg}

          {pill(366, 544, "Frozen  •  0% Forgetting", 162, 26, "#EEF2FF", "#4338CA", "#C7D2FE", 11.2, "700")}
        </g>
        """

    # -----------------------------------------------------------------------
    # 3. Top Auxiliary: Domain Memory Bank (x=518..1076, y=86..210)
    # -----------------------------------------------------------------------
    def domain_memory_card() -> str:
        return f"""
        <g>
          <rect x="518" y="86" width="558" height="124" rx="18" fill="#FAF5FF" stroke="#8B5CF6" stroke-width="2" filter="url(#cardShadow)"/>

          <!-- Left Gear + Database Emblem -->
          <g transform="translate(566, 148)">
            <circle cx="0" cy="0" r="30" fill="#EDE9FE" stroke="#8B5CF6" stroke-width="1.6"/>
            <g fill="#7C3AED">
              <rect x="-4" y="-27" width="8" height="6" rx="1.5"/>
              <rect x="-4" y="21" width="8" height="6" rx="1.5"/>
              <rect x="-27" y="-4" width="6" height="8" rx="1.5"/>
              <rect x="21" y="-4" width="6" height="8" rx="1.5"/>
              <rect x="-4" y="-27" width="8" height="6" rx="1.5" transform="rotate(45)"/>
              <rect x="-4" y="21" width="8" height="6" rx="1.5" transform="rotate(45)"/>
              <rect x="-27" y="-4" width="6" height="8" rx="1.5" transform="rotate(45)"/>
              <rect x="21" y="-4" width="6" height="8" rx="1.5" transform="rotate(45)"/>
            </g>
            <circle cx="0" cy="0" r="22" fill="#7C3AED"/>
            <ellipse cx="0" cy="-9" rx="11.5" ry="4" fill="#FFFFFF"/>
            <path d="M-11.5,-9 L-11.5,9 C-11.5,11.5 11.5,11.5 11.5,9 L11.5,-9" fill="none" stroke="#FFFFFF" stroke-width="2"/>
            <path d="M-11.5,-2 C-11.5,0.6 11.5,0.6 11.5,-2" fill="none" stroke="#FFFFFF" stroke-width="1.8"/>
            <path d="M-11.5,4.2 C-11.5,6.8 11.5,6.8 11.5,4.2" fill="none" stroke="#FFFFFF" stroke-width="1.8"/>
          </g>

          <text x="612" y="132" font-family="{font}" font-size="16" font-weight="800" fill="#4C1D95">Domain Memory</text>
          <text x="612" y="152" font-family="{font}" font-size="11.5" font-weight="600" fill="#6D28D9">Dual-View Signatures</text>
          {pill(674, 180, "0.74 MB / task", 124, 24, "#EDE9FE", "#5B21B6", "#C4B5FD", 11.2, "700")}

          <line x1="760" y1="104" x2="760" y2="192" stroke="#DDD6FE" stroke-width="1.5" stroke-dasharray="4 4"/>

          <!-- Mini-Illustration 1: Visual Clusters (Gaussian Ellipses) -->
          <g transform="translate(778, 100)">
            <rect x="0" y="0" width="136" height="96" rx="12" fill="#FFFFFF" stroke="#DDD6FE" stroke-width="1.3"/>
            <ellipse cx="38" cy="36" rx="22" ry="15" transform="rotate(-18 38 36)" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.3" stroke-dasharray="3 2"/>
            <circle cx="32" cy="33" r="3" fill="#2563EB"/><circle cx="42" cy="30" r="3" fill="#3B82F6"/>
            <circle cx="38" cy="40" r="3" fill="#1D4ED8"/><circle cx="47" cy="38" r="2.5" fill="#60A5FA"/>

            <ellipse cx="96" cy="30" rx="20" ry="13" transform="rotate(15 96 30)" fill="#D1FAE5" stroke="#059669" stroke-width="1.3" stroke-dasharray="3 2"/>
            <circle cx="90" cy="28" r="3" fill="#059669"/><circle cx="101" cy="27" r="3" fill="#10B981"/>
            <circle cx="96" cy="35" r="2.8" fill="#047857"/>

            <ellipse cx="76" cy="58" rx="21" ry="12" transform="rotate(-8 76 58)" fill="#F3E8FF" stroke="#7C3AED" stroke-width="1.3" stroke-dasharray="3 2"/>
            <circle cx="69" cy="57" r="2.8" fill="#7C3AED"/><circle cx="81" cy="56" r="2.8" fill="#9333EA"/>
            <circle cx="75" cy="62" r="2.6" fill="#6D28D9"/>

            <text x="68" y="86" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="700" fill="#334155">Visual Clusters</text>
          </g>

          <!-- Mini-Illustration 2: Text Alignment -->
          <g transform="translate(926, 100)">
            <rect x="0" y="0" width="136" height="96" rx="12" fill="#FFFFFF" stroke="#DDD6FE" stroke-width="1.3"/>
            <!-- Mini Image Icon (top-left) -->
            <rect x="12" y="13" width="46" height="22" rx="6" fill="#E0F2FE" stroke="#38BDF8" stroke-width="1.1"/>
            <text x="35" y="27.5" text-anchor="middle" font-family="{font}" font-size="8.8" font-weight="800" fill="#0369A1">Image z</text>
            <!-- Mini Text Tag (bottom-left) -->
            <rect x="12" y="43" width="46" height="22" rx="6" fill="#EDE9FE" stroke="#8B5CF6" stroke-width="1.1"/>
            <text x="35" y="57.5" text-anchor="middle" font-family="{font}" font-size="8.8" font-weight="800" fill="#6D28D9">Text W</text>
            <!-- Matching Cosine Links -->
            <path d="M58,24 L74,34 M58,54 L74,40" stroke="#8B5CF6" stroke-width="1.6" stroke-linecap="round"/>
            <!-- Aligned Score Bars -->
            <rect x="78" y="17" width="46" height="9" rx="4" fill="#7C3AED"/>
            <rect x="78" y="33" width="34" height="9" rx="4" fill="#38BDF8"/>
            <rect x="78" y="49" width="22" height="9" rx="4" fill="#34D399"/>

            <text x="68" y="86" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="700" fill="#334155">Text Alignment</text>
          </g>
        </g>
        """

    # -----------------------------------------------------------------------
    # 4. Level 1: Conformal Domain Gate (Col 3: x=518..778, y=282..578)
    # -----------------------------------------------------------------------
    def level1_card() -> str:
        return f"""
        <g>
          <rect x="518" y="282" width="260" height="296" rx="18" fill="#FFFFFF" stroke="#0284C7" stroke-width="2.2" filter="url(#cardShadow)"/>
          <path d="M518,300 Q518,282 536,282 L760,282 Q778,282 778,300 L778,334 L518,334 Z" fill="url(#oceanHeader)"/>

          <rect x="532" y="295" width="70" height="24" rx="12" fill="#FFFFFF" opacity="0.22"/>
          <text x="567" y="311" text-anchor="middle" font-family="{font}" font-size="11" font-weight="800" fill="#FFFFFF">LEVEL 1</text>

          <rect x="698" y="295" width="66" height="24" rx="12" fill="#0C4A6E" opacity="0.45"/>
          <text x="731" y="311" text-anchor="middle" font-family="{font}" font-size="11" font-weight="700" fill="#E0F2FE">0.46 ms</text>

          <text x="648" y="364" text-anchor="middle" font-family="{font}" font-size="16" font-weight="800" fill="#0F172A">Conformal Gate</text>
          <text x="648" y="384" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="#0369A1">Known vs. Unseen Domain</text>

          <!-- Miniature Statistical Conformal Bell Curve Graphic (text 100% clear of curve!) -->
          <g transform="translate(540, 398)">
            <rect x="0" y="0" width="216" height="114" rx="13" fill="#F0F9FF" stroke="#BAE6FD" stroke-width="1.3"/>
            <line x1="14" y1="84" x2="202" y2="84" stroke="#94A3B8" stroke-width="1.4"/>
            <!-- Wider smooth Bell Curve so '95% Match' fits comfortably inside -->
            <path d="M 16,84 C 34,84 44,68 58,38 C 72,14 96,10 116,24 C 132,36 144,60 156,73 L 156,84 Z"
                  fill="url(#bellBlue)" opacity="0.92"/>
            <path d="M 156,73 C 168,81 182,84 200,84 L 156,84 Z"
                  fill="#F59E0B" opacity="0.9"/>
            <path d="M 16,84 C 34,84 44,68 58,38 C 72,14 96,10 116,24 C 132,36 144,60 156,73 C 168,81 182,84 200,84"
                  fill="none" stroke="#0284C7" stroke-width="2.4" stroke-linecap="round"/>
            <!-- Cutoff Threshold Vertical Line -->
            <line x1="156" y1="14" x2="156" y2="88" stroke="#D97706" stroke-width="2.2" stroke-dasharray="4 3"/>
            <circle cx="156" cy="73" r="4" fill="#D97706" stroke="#FFFFFF" stroke-width="1.5"/>

            <!-- Clean Labels 100% Inside Clear Regions -->
            <text x="94" y="65" text-anchor="middle" font-family="{font}" font-size="10.8" font-weight="800" fill="#0369A1">95% Match</text>
            <text x="181" y="48" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="800" fill="#B45309">5% Tail</text>
            <text x="181" y="61" text-anchor="middle" font-family="{font}" font-size="9.5" font-weight="700" fill="#D97706">(Pass)</text>
            <text x="108" y="102" text-anchor="middle" font-family="{font}" font-size="10" font-weight="700" fill="#475569">Exact-LOO Calibration  •  α = 0.05</text>
          </g>

          {pill(588, 544, "✓ Known", 94, 26, "#ECFDF5", "#047857", "#A7F3D0", 11.2, "700")}
          {pill(706, 544, "↷ Unseen", 100, 26, "#FFFBEB", "#B45309", "#FDE68A", 11.2, "700")}
        </g>
        """

    # -----------------------------------------------------------------------
    # 5. Col 4 Upper: Known Domain Path (Emerald Container x=884..1396, y=246..468)
    # -----------------------------------------------------------------------
    def known_domain_zone() -> str:
        chip_w, chip_h = 34, 25
        gx0, gy0 = 916, 336
        chips = []
        chip_bg_dim = ["#DBEAFE", "#FCE7F3", "#FEF3C7", "#10B981", "#E0E7FF",
                       "#CCFBF1", "#FEE2E2", "#F3E8FF", "#ECFCCB", "#E0F2FE"]
        for i in range(10):
            r, c = divmod(i, 5)
            cx = gx0 + c * 39
            cy = gy0 + r * 33
            if i == 3:
                chips.append(
                    f"<g>"
                    f'<rect x="{cx-2.5}" y="{cy-2.5}" width="{chip_w+5}" height="{chip_h+5}" rx="8.5" fill="#10B981" opacity="0.25"/>'
                    f'<rect x="{cx}" y="{cy}" width="{chip_w}" height="{chip_h}" rx="6.5" fill="#059669" stroke="#047857" stroke-width="1.6"/>'
                    f'<text x="{cx+chip_w/2}" y="{cy+16.5}" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="800" fill="#FFFFFF">T4</text>'
                    f'<circle cx="{cx+chip_w-2}" cy="{cy+2}" r="5.5" fill="#FACC15" stroke="#FFFFFF" stroke-width="1.2"/>'
                    f'<path d="M{cx+chip_w-3.2},{cy+1.8} L{cx+chip_w-1.8},{cy+3.3} L{cx+chip_w+0.3},{cy+0.4}" fill="none" stroke="#065F46" stroke-width="1.4" stroke-linecap="round"/>'
                    f"</g>"
                )
            else:
                chips.append(
                    f'<g opacity="0.45">'
                    f'<rect x="{cx}" y="{cy}" width="{chip_w}" height="{chip_h}" rx="6" fill="{chip_bg_dim[i]}" stroke="#94A3B8" stroke-width="1"/>'
                    f'<text x="{cx+chip_w/2}" y="{cy+16.2}" text-anchor="middle" font-family="{font}" font-size="9.5" font-weight="700" fill="#475569">T{i+1}</text>'
                    f"</g>"
                )
        chips_svg = "\n".join(chips)

        return f"""
        <g>
          <rect x="884" y="246" width="512" height="222" rx="20" fill="#ECFDF5" stroke="#10B981" stroke-width="1.8" stroke-dasharray="7 5"/>
          <rect x="900" y="234" width="166" height="24" rx="12" fill="#059669"/>
          <text x="983" y="250" text-anchor="middle" font-family="{font}" font-size="11.2" font-weight="800" fill="#FFFFFF">KNOWN DOMAIN PATH</text>

          <!-- Card 4A: Sparse Top-1 MMRL++ Specialists -->
          <rect x="900" y="274" width="222" height="178" rx="15" fill="#FFFFFF" stroke="#10B981" stroke-width="1.8" filter="url(#softShadowSm)"/>
          <text x="1011" y="302" text-anchor="middle" font-family="{font}" font-size="14" font-weight="800" fill="#065F46">MMRL++ Specialists</text>
          <text x="1011" y="320" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="600" fill="#047857">Only Top-1 Activated</text>
          {chips_svg}
          {pill(962, 428, "Top-1 Sparse", 92, 23, "#D1FAE5", "#065F46", "#6EE7B7", 10.5, "700")}
          {pill(1062, 428, "O(1) • 10.2×", 94, 23, "#FEF3C7", "#92400E", "#FCD34D", 10.5, "800")}

          <!-- Connecting Arrow 4A -> 4B -->
          <line x1="1122" y1="363" x2="1154" y2="363" stroke="#059669" stroke-width="2.6" marker-end="url(#arrowEmerald)"/>

          <!-- Card 4B: Level 2 Base vs. Novel Gate -->
          <rect x="1158" y="274" width="222" height="178" rx="15" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.8" filter="url(#softShadowSm)"/>
          <path d="M1158,289 Q1158,274 1173,274 L1365,274 Q1380,274 1380,289 L1380,310 L1158,310 Z" fill="url(#tealHeader)"/>
          <text x="1196" y="296.5" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="800" fill="#FFFFFF">LEVEL 2</text>
          <text x="1304" y="296.5" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="700" fill="#CCFBF1">Base-Only LCO</text>

          <text x="1269" y="331" text-anchor="middle" font-family="{font}" font-size="13.5" font-weight="800" fill="#0F172A">Base vs. Novel Gate</text>

          <!-- Mini Visual Switch Node + Two Branch Pills -->
          <g transform="translate(1169, 344)">
            <circle cx="17" cy="36" r="13" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.8"/>
            <path d="M11,36 L16,36 L21,30 M16,36 L21,42" fill="none" stroke="#0F766E" stroke-width="2" stroke-linecap="round"/>

            <path d="M30,32 C41,30 43,18 53,18" fill="none" stroke="#4F46E5" stroke-width="2" marker-end="url(#arrowIndigoSm)"/>
            <path d="M30,40 C41,42 43,54 53,54" fill="none" stroke="#0D9488" stroke-width="2" marker-end="url(#arrowTealSm)"/>

            <rect x="57" y="3" width="142" height="30" rx="9" fill="#EEF2FF" stroke="#818CF8" stroke-width="1.3"/>
            <circle cx="73" cy="18" r="8" fill="#4F46E5"/>
            <path d="M69,18 L73,14.5 L77,18 L73,21.5 Z" fill="#FFFFFF"/>
            <text x="136" y="22" text-anchor="middle" font-family="{font}" font-size="11.2" font-weight="800" fill="#3730A3">Base  →  Fusion</text>

            <rect x="57" y="39" width="142" height="30" rx="9" fill="#F0FDFA" stroke="#2DD4BF" stroke-width="1.3"/>
            <circle cx="73" cy="54" r="8" fill="#0D9488"/>
            <path d="M73,49 L74.4,52.6 L78,54 L74.4,55.4 L73,59 L71.6,55.4 L68,54 L71.6,52.6 Z" fill="#FFFFFF"/>
            <text x="136" y="58" text-anchor="middle" font-family="{font}" font-size="11.2" font-weight="800" fill="#115E59">Novel  →  Class</text>
          </g>

          {pill(1269, 434, "Zero Novel Leakage", 142, 22, "#F0FDFA", "#0F766E", "#99F6E4", 10.4, "700")}
        </g>
        """

    # -----------------------------------------------------------------------
    # 6. Col 4 Lower: Zero-Shot CLIP Fallback (Warm Amber x=884..1396, y=494..612)
    # -----------------------------------------------------------------------
    def fallback_card() -> str:
        return f"""
        <g>
          <rect x="884" y="494" width="512" height="118" rx="18" fill="#FFFBEB" stroke="#F59E0B" stroke-width="2" filter="url(#cardShadow)"/>

          <!-- Left Globe + Sparkle Emblem -->
          <g transform="translate(944, 553)">
            <circle cx="0" cy="0" r="32" fill="#FEF3C7" stroke="#F59E0B" stroke-width="1.6"/>
            <circle cx="0" cy="0" r="19" fill="#FFFFFF" stroke="#D97706" stroke-width="2"/>
            <ellipse cx="0" cy="0" rx="9" ry="19" fill="none" stroke="#F59E0B" stroke-width="1.6"/>
            <line x1="-19" y1="0" x2="19" y2="0" stroke="#F59E0B" stroke-width="1.6"/>
            <path d="M-15,-9.5 Q0,-6 15,-9.5" fill="none" stroke="#F59E0B" stroke-width="1.3"/>
            <path d="M-15,9.5 Q0,6 15,9.5" fill="none" stroke="#F59E0B" stroke-width="1.3"/>
            <path d="M21,-22 L23,-16 L29,-14 L23,-12 L21,-6 L19,-12 L13,-14 L19,-16 Z" fill="#D97706"/>
          </g>

          <!-- Center Title -->
          <text x="996" y="538" font-family="{font}" font-size="16" font-weight="800" fill="#78350F">Zero-Shot CLIP Fallback</text>
          <text x="996" y="559" font-family="{font}" font-size="11.8" font-weight="600" fill="#B45309">Frozen Generalist  •  All Classes</text>
          {pill(1078, 586, "Protects Unseen Transfer", 164, 24, "#FEF3C7", "#92400E", "#FCD34D", 10.8, "700")}

          <!-- Right Smooth Blend Mini-Graphic -->
          <g transform="translate(1240, 512)">
            <rect x="0" y="0" width="138" height="82" rx="12" fill="#FFFFFF" stroke="#FDE68A" stroke-width="1.5"/>
            <path d="M16,50 C44,50 52,18 82,18 L122,18" fill="none" stroke="#059669" stroke-width="2.5" stroke-linecap="round"/>
            <path d="M16,18 L54,18 C84,18 92,50 122,50" fill="none" stroke="#D97706" stroke-width="2.5" stroke-linecap="round" stroke-dasharray="4 3"/>
            <circle cx="69" cy="34" r="4.5" fill="#0EA5E9" stroke="#FFFFFF" stroke-width="1.5"/>
            <text x="69" y="70" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="800" fill="#92400E">Smooth Blend</text>
          </g>
        </g>
        """

    # -----------------------------------------------------------------------
    # 7. Col 5: Final Output Card (x=1456..1626, y=334..548)
    # -----------------------------------------------------------------------
    def output_card() -> str:
        return f"""
        <g>
          <rect x="1456" y="334" width="170" height="214" rx="18" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" filter="url(#cardShadow)"/>
          <path d="M1456,352 Q1456,334 1474,334 L1608,334 Q1626,334 1626,352 L1626,384 L1456,384 Z" fill="url(#navyHeader)"/>
          <text x="1541" y="365" text-anchor="middle" font-family="{font}" font-size="14.5" font-weight="800" fill="#FFFFFF">Final Output</text>

          <g transform="translate(1474, 402)">
            <rect x="0" y="0" width="134" height="78" rx="12" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.3"/>
            <rect x="12" y="13" width="90" height="14" rx="5" fill="#10B981"/>
            <circle cx="115" cy="20" r="8" fill="#059669"/>
            <path d="M111.5,20 L114,22.5 L118.5,17.5" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
            <rect x="12" y="34" width="46" height="11" rx="4" fill="#CBD5E1"/>
            <rect x="12" y="52" width="26" height="11" rx="4" fill="#E2E8F0"/>
          </g>

          {pill(1541, 502, "Known + Unseen", 136, 23, "#ECFDF5", "#047857", "#A7F3D0", 10.8, "700")}
          {pill(1541, 530, "Zero Task Oracle", 136, 23, "#F1F5F9", "#334155", "#CBD5E1", 10.8, "700")}
        </g>
        """

    # -----------------------------------------------------------------------
    # 8. Bottom Decoupled Strip: Level 3 Open-World Safety Shield (y=694..900)
    # -----------------------------------------------------------------------
    def level3_strip() -> str:
        return f"""
        <g>
          <line x1="34" y1="654" x2="1626" y2="654" stroke="#FB7185" stroke-width="2" stroke-dasharray="8 6"/>
          {pill(1126, 654, "Decoupled Safety Track (Track 3 Only)  •  Zero Transfer Cost", 432, 28, "#FFF1F2", "#BE123C", "#FDA4AF", 11.8, "800")}

          <rect x="34" y="694" width="1592" height="206" rx="20" fill="#FFF1F2" stroke="#F43F5E" stroke-width="2.2" filter="url(#cardShadow)"/>

          <!-- Left Emblem Block -->
          <g transform="translate(54, 712)">
            <rect x="0" y="0" width="256" height="170" rx="15" fill="#FFFFFF" stroke="#FECDD3" stroke-width="1.5"/>
            <rect x="18" y="14" width="70" height="23" rx="11.5" fill="#E11D48"/>
            <text x="53" y="29.5" text-anchor="middle" font-family="{font}" font-size="10.8" font-weight="800" fill="#FFFFFF">LEVEL 3</text>
            {pill(180, 25.5, "96.3% AUROC", 114, 23, "#FFE4E6", "#BE123C", "#FDA4AF", 10.8, "800")}

            <g transform="translate(58, 102)">
              <path d="M0,-34 L28,-22 L28,2 C28,22 14,34 0,40 C-14,34 -28,22 -28,2 L-28,-22 Z"
                    fill="url(#roseShield)" stroke="#BE123C" stroke-width="2"/>
              <path d="M0,-26 L20,-17 L20,1 C20,16 10,25 0,30 C-10,25 -20,16 -20,1 L-20,-17 Z"
                    fill="#FFFFFF" opacity="0.22"/>
              <path d="M-10,2 L-3,9 L12,-8" fill="none" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
            </g>

            <text x="172" y="92" text-anchor="middle" font-family="{font}" font-size="16" font-weight="800" fill="#881337">OOD Safety</text>
            <text x="172" y="114" text-anchor="middle" font-family="{font}" font-size="16" font-weight="800" fill="#881337">Shield</text>
            <text x="172" y="138" text-anchor="middle" font-family="{font}" font-size="11" font-weight="600" fill="#BE123C">Open-World Guard</text>
          </g>

          <!-- Top Input: Visual Score -->
          <g transform="translate(454, 718)">
            <rect x="0" y="0" width="224" height="66" rx="13" fill="#FFFFFF" stroke="#0284C7" stroke-width="1.8" filter="url(#softShadowSm)"/>
            <circle cx="32" cy="33" r="18" fill="#E0F2FE"/>
            <circle cx="27" cy="29" r="3.5" fill="#0284C7"/>
            <circle cx="37" cy="28" r="3" fill="#0EA5E9"/>
            <circle cx="32" cy="38" r="3.5" fill="#0369A1"/>
            <ellipse cx="32" cy="33" rx="11" ry="8" fill="none" stroke="#0284C7" stroke-width="1.2" stroke-dasharray="2.5 2"/>
            <text x="64" y="29" font-family="{font}" font-size="13.5" font-weight="800" fill="#0C4A6E">Visual Score</text>
            <text x="64" y="48" font-family="{font}" font-size="11" font-weight="600" fill="#0284C7">Conformal p-value</text>
          </g>

          <!-- Bottom Input: CLIP MCM -->
          <g transform="translate(454, 810)">
            <rect x="0" y="0" width="224" height="66" rx="13" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1.8" filter="url(#softShadowSm)"/>
            <circle cx="32" cy="33" r="18" fill="#EDE9FE"/>
            <path d="M32,22 L34.8,29.2 L42,32 L34.8,34.8 L32,42 L29.2,34.8 L22,32 L29.2,29.2 Z" fill="#7C3AED"/>
            <text x="64" y="29" font-family="{font}" font-size="13.5" font-weight="800" fill="#4C1D95">CLIP MCM</text>
            <text x="64" y="48" font-family="{font}" font-size="11" font-weight="600" fill="#7C3AED">Zero-Shot Text Score</text>
          </g>

          <!-- Combine Curves into Conjunctive Multiply Badge -->
          <path d="M678,751 C708,751 710,796 732,796" fill="none" stroke="#0284C7" stroke-width="2.4"/>
          <path d="M678,843 C708,843 710,796 732,796" fill="none" stroke="#7C3AED" stroke-width="2.4"/>
          <circle cx="754" cy="796" r="22" fill="#E11D48" filter="url(#softShadowSm)"/>
          <text x="754" y="803.5" text-anchor="middle" font-family="{font}" font-size="22" font-weight="800" fill="#FFFFFF">×</text>
          <text x="754" y="836" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="800" fill="#BE123C">AND</text>

          <line x1="776" y1="796" x2="820" y2="796" stroke="#E11D48" stroke-width="2.6" marker-end="url(#arrowRose)"/>

          <!-- Conjunctive Safety Meter Card -->
          <g transform="translate(824, 722)">
            <rect x="0" y="0" width="286" height="148" rx="15" fill="#FFFFFF" stroke="#FDA4AF" stroke-width="1.8" filter="url(#softShadowSm)"/>
            <text x="143" y="32" text-anchor="middle" font-family="{font}" font-size="14.5" font-weight="800" fill="#0F172A">Conjunctive Gate</text>
            <text x="143" y="51" text-anchor="middle" font-family="{font}" font-size="11" font-weight="600" fill="#64748B">Visual × Text Agreement</text>

            <rect x="22" y="74" width="242" height="24" rx="12" fill="url(#safetyBar)"/>
            <line x1="143" y1="64" x2="143" y2="108" stroke="#0F172A" stroke-width="2.8" stroke-linecap="round"/>
            <circle cx="143" cy="86" r="6" fill="#FFFFFF" stroke="#0F172A" stroke-width="2.5"/>

            <text x="48" y="126" text-anchor="middle" font-family="{font}" font-size="11" font-weight="800" fill="#BE123C">Low (OOD)</text>
            <text x="143" y="126" text-anchor="middle" font-family="{font}" font-size="10.5" font-weight="700" fill="#334155">Threshold</text>
            <text x="238" y="126" text-anchor="middle" font-family="{font}" font-size="11" font-weight="800" fill="#047857">High (ID)</text>
          </g>

          <!-- 2-Way Clean Outcome Fork -->
          <path d="M1110,796 C1148,796 1148,752 1190,752" fill="none" stroke="#059669" stroke-width="2.8" marker-end="url(#arrowEmerald)"/>
          <path d="M1110,796 C1148,796 1148,842 1190,842" fill="none" stroke="#E11D48" stroke-width="2.8" marker-end="url(#arrowRose)"/>

          <!-- Outcome 1: Accept (In-Domain) -->
          <g transform="translate(1194, 718)">
            <rect x="0" y="0" width="408" height="68" rx="14" fill="#ECFDF5" stroke="#10B981" stroke-width="2" filter="url(#softShadowSm)"/>
            <circle cx="38" cy="34" r="20" fill="#10B981"/>
            <path d="M29,34 L35.5,40.5 L47.5,27.5" fill="none" stroke="#FFFFFF" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>
            <text x="74" y="31" font-family="{font}" font-size="15.5" font-weight="800" fill="#065F46">Accept Prediction</text>
            <text x="74" y="51" font-family="{font}" font-size="11.5" font-weight="600" fill="#047857">In-Domain Sample</text>
            {pill(338, 34, "ID Safe", 86, 26, "#D1FAE5", "#065F46", "#6EE7B7", 11.2, "800")}
          </g>

          <!-- Outcome 2: Reject / Abstain (Open-World OOD) -->
          <g transform="translate(1194, 806)">
            <rect x="0" y="0" width="408" height="68" rx="14" fill="#FFFFFF" stroke="#E11D48" stroke-width="2" filter="url(#softShadowSm)"/>
            <g transform="translate(38, 34)">
              <polygon points="-9,-20 9,-20 20,-9 20,9 9,20 -9,20 -20,9 -20,-9" fill="#E11D48"/>
              <line x1="-8" y1="-8" x2="8" y2="8" stroke="#FFFFFF" stroke-width="3.6" stroke-linecap="round"/>
              <line x1="8" y1="-8" x2="-8" y2="8" stroke="#FFFFFF" stroke-width="3.6" stroke-linecap="round"/>
            </g>
            <text x="74" y="31" font-family="{font}" font-size="15.5" font-weight="800" fill="#881337">Reject / Abstain</text>
            <text x="74" y="51" font-family="{font}" font-size="11.5" font-weight="600" fill="#BE123C">Open-World OOD</text>
            {pill(338, 34, "OOD Blocked", 104, 26, "#FFE4E6", "#9F1239", "#FDA4AF", 11.0, "800")}
          </g>
        </g>
        """

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <filter id="cardShadow" x="-10%" y="-10%" width="124%" height="128%">
      <feDropShadow dx="0" dy="6" stdDeviation="8" flood-color="#0F172A" flood-opacity="0.08"/>
    </filter>
    <filter id="softShadowSm" x="-12%" y="-12%" width="128%" height="132%">
      <feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>

    <linearGradient id="skyGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#7DD3FC"/>
    </linearGradient>
    <linearGradient id="blossomBg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FFF1F2"/>
      <stop offset="100%" stop-color="#FECDD3"/>
    </linearGradient>
    <linearGradient id="peachBg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FFF7ED"/>
      <stop offset="100%" stop-color="#FED7AA"/>
    </linearGradient>
    <linearGradient id="indigoHeader" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#4F46E5"/>
      <stop offset="100%" stop-color="#6366F1"/>
    </linearGradient>
    <linearGradient id="oceanHeader" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0369A1"/>
      <stop offset="100%" stop-color="#0284C7"/>
    </linearGradient>
    <linearGradient id="tealHeader" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0F766E"/>
      <stop offset="100%" stop-color="#0D9488"/>
    </linearGradient>
    <linearGradient id="navyHeader" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0F172A"/>
      <stop offset="100%" stop-color="#1E293B"/>
    </linearGradient>
    <linearGradient id="bellBlue" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.52"/>
      <stop offset="100%" stop-color="#BAE6FD" stop-opacity="0.16"/>
    </linearGradient>
    <linearGradient id="roseShield" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#F43F5E"/>
      <stop offset="100%" stop-color="#BE123C"/>
    </linearGradient>
    <linearGradient id="safetyBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#E11D48"/>
      <stop offset="46%" stop-color="#FB7185"/>
      <stop offset="54%" stop-color="#34D399"/>
      <stop offset="100%" stop-color="#059669"/>
    </linearGradient>
    <linearGradient id="titleBadge" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="50%" stop-color="#4F46E5"/>
      <stop offset="100%" stop-color="#0D9488"/>
    </linearGradient>

    <marker id="arrowSlate" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 10.5 6 L 1 10.5 z" fill="#334155"/>
    </marker>
    <marker id="arrowIndigo" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 10.5 6 L 1 10.5 z" fill="#4F46E5"/>
    </marker>
    <marker id="arrowIndigoSm" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 10.5 6 L 1 10.5 z" fill="#4F46E5"/>
    </marker>
    <marker id="arrowTealSm" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 10.5 6 L 1 10.5 z" fill="#0D9488"/>
    </marker>
    <marker id="arrowViolet" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 10.5 6 L 1 10.5 z" fill="#7C3AED"/>
    </marker>
    <marker id="arrowOcean" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 10.5 6 L 1 10.5 z" fill="#0284C7"/>
    </marker>
    <marker id="arrowEmerald" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 10.5 6 L 1 10.5 z" fill="#059669"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 10.5 6 L 1 10.5 z" fill="#D97706"/>
    </marker>
    <marker id="arrowRose" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 10.5 6 L 1 10.5 z" fill="#E11D48"/>
    </marker>

    <pattern id="bgDots" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1.1" fill="#CBD5E1" opacity="0.38"/>
    </pattern>
  </defs>

  <!-- Crisp White Canvas + Subtle Modern Dot Grid -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  <rect x="0" y="0" width="{W}" height="{H}" fill="url(#bgDots)"/>

  <!-- ======================= TOP HEADER BAR ======================= -->
  <g>
    <rect x="34" y="22" width="152" height="40" rx="12" fill="url(#titleBadge)"/>
    <text x="110" y="48.5" text-anchor="middle" font-family="{font}" font-size="19" font-weight="900" letter-spacing="0.6" fill="#FFFFFF">SENTRY-VL</text>

    <text x="204" y="48.5" font-family="{font}" font-size="21" font-weight="800" fill="#0F172A">3-Level Hierarchical Continual Vision-Language Architecture</text>

    {pill(1254, 42, "0% Forgetting", 118, 28, "#EEF2FF", "#4338CA", "#C7D2FE", 11.8, "800")}
    {pill(1386, 42, "O(1) Routing", 118, 28, "#ECFDF5", "#047857", "#A7F3D0", 11.8, "800")}
    {pill(1538, 42, "Zero Task Oracle", 156, 28, "#FFF1F2", "#BE123C", "#FDA4AF", 11.8, "800")}
  </g>

  <!-- ======================= COL 1: INPUT STREAM ======================= -->
  <g>
    <rect x="34" y="282" width="192" height="296" rx="18" fill="#F8FAFC" stroke="#94A3B8" stroke-width="2" filter="url(#cardShadow)"/>
    <text x="130" y="314" text-anchor="middle" font-family="{font}" font-size="15.5" font-weight="800" fill="#0F172A">Input Image</text>
    {pill(130, 333, "Unlabelled Stream", 122, 18, "#E2E8F0", "#475569", "none", 9.8, "700")}
    {input_tiles()}
  </g>

  <!-- ======================= COL 2: FROZEN CLIP ======================= -->
  {clip_card()}

  <!-- ======================= TOP AUX: DOMAIN MEMORY ======================= -->
  {domain_memory_card()}

  <!-- ======================= COL 3: LEVEL 1 GATE ======================= -->
  {level1_card()}

  <!-- ======================= COL 4 UPPER: KNOWN DOMAIN ======================= -->
  {known_domain_zone()}

  <!-- ======================= COL 4 LOWER: FALLBACK ======================= -->
  {fallback_card()}

  <!-- ======================= COL 5: FINAL OUTPUT ======================= -->
  {output_card()}

  <!-- ======================= ROW 3: LEVEL 3 SAFETY SHIELD ======================= -->
  {level3_strip()}

  <!-- ======================= CLEAN DIRECTIONAL CONNECTORS ======================= -->
  <g>
    <!-- Input -> Frozen CLIP -->
    <line x1="226" y1="430" x2="262" y2="430" stroke="#334155" stroke-width="2.8" marker-end="url(#arrowSlate)"/>

    <!-- Frozen CLIP -> Level 1 -->
    <line x1="466" y1="430" x2="514" y2="430" stroke="#4F46E5" stroke-width="2.8" marker-end="url(#arrowIndigo)"/>

    <!-- Domain Memory -> Level 1 (Dashed Vertical Feed) -->
    <line x1="648" y1="210" x2="648" y2="278" stroke="#7C3AED" stroke-width="2.6" stroke-dasharray="6 4" marker-end="url(#arrowViolet)"/>
    {pill(736, 244, "Exact-LOO Signatures", 142, 23, "#FFFFFF", "#6D28D9", "#C4B5FD", 10.6, "700")}

    <!-- Level 1 -> Known Domain Path (Emerald Curved Fork, Pill 100% clear of line!) -->
    <path d="M778,402 C822,402 828,362 880,362" fill="none" stroke="#059669" stroke-width="3" marker-end="url(#arrowEmerald)"/>
    {pill(824, 344, "Known", 68, 22, "#ECFDF5", "#047857", "#6EE7B7", 10.8, "800")}

    <!-- Level 1 -> Zero-Shot Fallback (Amber Curved Fork, Pill 100% clear of line!) -->
    <path d="M778,468 C822,468 828,552 880,552" fill="none" stroke="#D97706" stroke-width="3" marker-end="url(#arrowAmber)"/>
    {pill(816, 558, "Unseen", 72, 22, "#FFFBEB", "#B45309", "#FCD34D", 10.8, "800")}

    <!-- Known Domain (directly from Level 2 Card 4B) -> Final Output -->
    <path d="M1380,363 L1396,363 C1424,363 1426,416 1452,416" fill="none" stroke="#059669" stroke-width="3" marker-end="url(#arrowEmerald)"/>

    <!-- Zero-Shot Fallback -> Final Output -->
    <path d="M1396,553 C1424,553 1426,466 1452,466" fill="none" stroke="#D97706" stroke-width="3" marker-end="url(#arrowAmber)"/>

    <!-- Decoupled Dashed Tap 1: Frozen CLIP -> Level 3 CLIP MCM -->
    <path d="M366,578 L366,826 Q366,843 383,843 L450,843" fill="none" stroke="#7C3AED" stroke-width="2.5" stroke-dasharray="6 4" marker-end="url(#arrowViolet)"/>
    {pill(366, 654, "CLIP Features", 104, 23, "#FFFFFF", "#6D28D9", "#C4B5FD", 10.6, "700")}

    <!-- Decoupled Dashed Tap 2: Level 1 Gate -> Level 3 Visual Score -->
    <line x1="566" y1="578" x2="566" y2="714" stroke="#0284C7" stroke-width="2.5" stroke-dasharray="6 4" marker-end="url(#arrowOcean)"/>
    {pill(566, 654, "Conformal Score", 122, 23, "#FFFFFF", "#0369A1", "#7DD3FC", 10.6, "700")}
  </g>
</svg>
"""
    return svg


def render_fig01(svg_path: Path, png_path: Path, width_px: int = 3600) -> tuple[Path, Path]:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    svg_content = build_svg()
    svg_path.write_text(svg_content, encoding="utf-8")

    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        raise RuntimeError("rsvg-convert is required to render SVG to PNG.")

    subprocess.run(
        [rsvg, "-w", str(width_px), "-o", str(png_path), str(svg_path)],
        check=True,
    )
    return svg_path, png_path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "results" / "final_v25" / "figures"
    svg_path = out_dir / "fig01_architecture_hierarchy.svg"
    png_path = out_dir / "fig01_architecture_hierarchy.png"
    render_fig01(svg_path, png_path)
    print(f"Rendered: {svg_path}")
    print(f"Rendered: {png_path}")


if __name__ == "__main__":
    main()
