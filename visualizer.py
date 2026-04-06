"""
utils/visualizer.py
=================================
Rich visualization tools for keyword extraction results.

Charts:
  - Interactive Plotly horizontal bar chart
  - Plotly radar chart (multi-method comparison)
  - Plotly scatter (frequency vs. score)
  - Word Cloud (PIL image → base64 / BytesIO)
  - Method overlap heatmap
"""

import io
import base64
from typing import Optional


class KeywordVisualizer:
    """
    Production visualization toolkit.
    All methods return Plotly figures or base64 image strings.
    """

    # ── Color palette ─────────────────────────────────────────────────────────
    METHOD_COLORS = {
        "tfidf":    "#9F7AEA",   # purple
        "yake":     "#F6AD55",   # orange
        "textrank": "#68D391",   # green
        "keybert":  "#63B3ED",   # blue
        "ensemble": "#FC8181",   # red/salmon
    }

    PILL_GRADIENT = [
        "#9F7AEA", "#8B5CF6", "#7C3AED",  # purple shades
        "#63B3ED", "#3B82F6", "#2563EB",  # blue shades
        "#68D391", "#34D399", "#10B981",  # green shades
    ]

    # ── Bar Chart ─────────────────────────────────────────────────────────────

    def bar_chart(self, keywords: list, title: str = "Keyword Scores",
                  method: str = "tfidf", top_n: int = 15):
        """
        Interactive horizontal bar chart of keyword scores.

        Parameters
        ----------
        keywords : list of (keyword, score) or list of dicts with 'keyword'/'score'
        """
        try:
            import plotly.graph_objects as go
            import plotly.express as px
        except ImportError:
            return None

        kws, scores = self._unpack(keywords, top_n)
        if not kws:
            return None

        color = self.METHOD_COLORS.get(method, "#9F7AEA")
        # Gradient colors based on rank
        bar_colors = [
            f"rgba({self._hex_to_rgb(color)}, {max(0.4, 1 - i*0.05)})"
            for i in range(len(kws))
        ]

        fig = go.Figure(go.Bar(
            x=scores[::-1],
            y=kws[::-1],
            orientation='h',
            marker=dict(
                color=bar_colors[::-1],
                line=dict(color='rgba(255,255,255,0.1)', width=0.5)
            ),
            text=[f"{s:.4f}" for s in scores[::-1]],
            textposition='outside',
            textfont=dict(color='#CBD5E0', size=11),
            hovertemplate='<b>%{y}</b><br>Score: %{x:.5f}<extra></extra>',
        ))

        fig.update_layout(
            title=dict(text=title, font=dict(color='#E2E8F0', size=16)),
            paper_bgcolor='rgba(15,12,41,0)',
            plot_bgcolor='rgba(255,255,255,0.02)',
            font=dict(color='#CBD5E0'),
            xaxis=dict(
                gridcolor='rgba(255,255,255,0.05)',
                title='Score',
                title_font=dict(color='#A0AEC0'),
            ),
            yaxis=dict(
                gridcolor='rgba(255,255,255,0.05)',
                tickfont=dict(size=12),
            ),
            margin=dict(l=20, r=60, t=50, b=20),
            height=max(300, len(kws) * 28 + 80),
        )
        return fig

    # ── Radar Chart ──────────────────────────────────────────────────────────

    def radar_chart(self, method_results: dict, top_keywords: list,
                    title: str = "Method Comparison"):
        """
        Spider/radar chart comparing keyword scores across methods.
        Uses top shared keywords as axes.
        """
        try:
            import plotly.graph_objects as go
        except ImportError:
            return None

        # Get common keywords across methods
        all_kws = {}
        for m, result in method_results.items():
            kws = result.keywords if hasattr(result, 'keywords') else result
            for kw, sc in kws:
                all_kws[kw] = all_kws.get(kw, 0) + sc

        axes = sorted(all_kws, key=all_kws.get, reverse=True)[:10]
        if len(axes) < 3:
            return None

        fig = go.Figure()
        for method, result in method_results.items():
            kws = result.keywords if hasattr(result, 'keywords') else result
            kw_dict = {kw: sc for kw, sc in kws}
            max_sc = max(kw_dict.values()) if kw_dict else 1.0
            values = [kw_dict.get(ax, 0.0) / max_sc for ax in axes]
            values.append(values[0])  # close the plot

            color = self.METHOD_COLORS.get(method, "#9F7AEA")
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=axes + [axes[0]],
                fill='toself',
                fillcolor=f"rgba({self._hex_to_rgb(color)}, 0.15)",
                line=dict(color=color, width=2),
                name=method.upper(),
                hovertemplate='<b>%{theta}</b><br>Score: %{r:.3f}<extra></extra>',
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, color='#4A5568',
                                gridcolor='rgba(255,255,255,0.06)'),
                angularaxis=dict(color='#CBD5E0'),
                bgcolor='rgba(255,255,255,0.02)',
            ),
            showlegend=True,
            legend=dict(font=dict(color='#CBD5E0')),
            paper_bgcolor='rgba(0,0,0,0)',
            title=dict(text=title, font=dict(color='#E2E8F0', size=15)),
            font=dict(color='#CBD5E0'),
            height=420,
        )
        return fig

    # ── Scatter Plot ─────────────────────────────────────────────────────────

    def scatter_chart(self, keywords: list, frequencies: dict = None,
                      title: str = "Score vs Frequency"):
        """Scatter plot: x=score, y=frequency, size=score."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            return None

        kws = []
        scores = []
        freqs = []
        for item in keywords[:30]:
            if isinstance(item, dict):
                kw, sc = item['keyword'], item['score']
            else:
                kw, sc = item
            kws.append(kw)
            scores.append(sc)
            freqs.append(frequencies.get(kw, 1) if frequencies else 1)

        if not kws:
            return None

        fig = go.Figure(go.Scatter(
            x=scores,
            y=freqs,
            mode='markers+text',
            text=kws,
            textposition='top center',
            textfont=dict(color='#CBD5E0', size=9),
            marker=dict(
                size=[s * 30 + 8 for s in scores],
                color=scores,
                colorscale='Purples',
                showscale=True,
                colorbar=dict(title='Score', tickfont=dict(color='#CBD5E0')),
                line=dict(color='rgba(255,255,255,0.3)', width=1),
            ),
            hovertemplate='<b>%{text}</b><br>Score: %{x:.4f}<br>Freq: %{y}<extra></extra>',
        ))

        fig.update_layout(
            title=dict(text=title, font=dict(color='#E2E8F0', size=15)),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(255,255,255,0.02)',
            xaxis=dict(title='Relevance Score', gridcolor='rgba(255,255,255,0.05)',
                       color='#CBD5E0'),
            yaxis=dict(title='Term Frequency', gridcolor='rgba(255,255,255,0.05)',
                       color='#CBD5E0'),
            font=dict(color='#CBD5E0'),
            height=380,
        )
        return fig

    # ── Overlap Heatmap ───────────────────────────────────────────────────────

    def overlap_heatmap(self, matrix: dict, title: str = "Method Keyword Overlap"):
        """Heatmap showing pairwise keyword overlap between methods."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            return None

        methods = list(matrix.keys())
        if not methods:
            return None

        z = [[matrix[m1].get(m2, 0) for m2 in methods] for m1 in methods]
        text_vals = [[f"{matrix[m1].get(m2, 0):.2f}" for m2 in methods]
                     for m1 in methods]

        fig = go.Figure(go.Heatmap(
            z=z,
            x=[m.upper() for m in methods],
            y=[m.upper() for m in methods],
            text=text_vals,
            texttemplate='%{text}',
            textfont=dict(color='white', size=14),
            colorscale=[[0, '#1a1040'], [0.5, '#6B46C1'], [1, '#E9D8FD']],
            showscale=True,
            hovertemplate='%{y} ∩ %{x}: %{z:.3f}<extra></extra>',
        ))

        fig.update_layout(
            title=dict(text=title, font=dict(color='#E2E8F0', size=15)),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#CBD5E0'),
            xaxis=dict(color='#CBD5E0'),
            yaxis=dict(color='#CBD5E0'),
            height=300,
        )
        return fig

    # ── Word Cloud ────────────────────────────────────────────────────────────

    def wordcloud_image(self, keywords: list,
                        width: int = 800, height: int = 400,
                        bg_color: str = "#0f0c29") -> Optional[bytes]:
        """
        Generate a word cloud PNG from keywords.

        Returns bytes of PNG image, or None if wordcloud not installed.
        """
        try:
            from wordcloud import WordCloud
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            return None

        if not keywords:
            return None

        # Build frequency dict from scores
        freq_dict = {}
        for item in keywords:
            if isinstance(item, dict):
                kw, sc = item['keyword'], item['score']
            elif isinstance(item, (tuple, list)):
                kw, sc = item
            else:
                continue
            freq_dict[kw] = max(sc * 1000, 1)

        if not freq_dict:
            return None

        try:
            wc = WordCloud(
                width=width,
                height=height,
                background_color=bg_color,
                colormap='cool',
                max_words=80,
                prefer_horizontal=0.8,
                relative_scaling=0.5,
                min_font_size=10,
                max_font_size=100,
                collocations=False,
            ).generate_from_frequencies(freq_dict)

            buf = io.BytesIO()
            plt.figure(figsize=(width / 72, height / 72), facecolor=bg_color)
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            plt.tight_layout(pad=0)
            plt.savefig(buf, format='PNG', bbox_inches='tight',
                        facecolor=bg_color, dpi=72)
            plt.close()
            buf.seek(0)
            return buf.read()
        except Exception:
            return None

    # ── Evaluation Bar Chart ──────────────────────────────────────────────────

    def evaluation_chart(self, comparison: dict, metric: str = "f1_score"):
        """Bar chart comparing methods by evaluation metric."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            return None

        methods = list(comparison.keys())
        values  = [comparison[m].get(metric, 0) for m in methods]
        colors  = [self.METHOD_COLORS.get(m, "#9F7AEA") for m in methods]

        fig = go.Figure(go.Bar(
            x=[m.upper() for m in methods],
            y=values,
            marker=dict(color=colors, line=dict(color='rgba(255,255,255,0.1)', width=0.5)),
            text=[f"{v:.4f}" for v in values],
            textposition='outside',
            textfont=dict(color='#E2E8F0'),
            hovertemplate='<b>%{x}</b><br>' + metric + ': %{y:.4f}<extra></extra>',
        ))

        fig.update_layout(
            title=dict(text=f"Method Comparison – {metric.replace('_',' ').title()}",
                       font=dict(color='#E2E8F0', size=15)),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(255,255,255,0.02)',
            xaxis=dict(color='#CBD5E0'),
            yaxis=dict(color='#CBD5E0', gridcolor='rgba(255,255,255,0.05)',
                       range=[0, min(max(values) * 1.3, 1.0)]),
            font=dict(color='#CBD5E0'),
            height=320,
        )
        return fig

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _unpack(self, keywords: list, top_n: int):
        """Convert various keyword formats to (names, scores) lists."""
        kws, scores = [], []
        for item in keywords[:top_n]:
            if isinstance(item, dict):
                kws.append(item['keyword'])
                scores.append(item['score'])
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                kws.append(str(item[0]))
                scores.append(float(item[1]))
        return kws, scores

    def _hex_to_rgb(self, hex_color: str) -> str:
        hex_color = hex_color.lstrip('#')
        r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        return f"{r},{g},{b}"
