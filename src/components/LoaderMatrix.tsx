/** Dot-matrix style loader (quiet, Obsidian-adjacent). */
export function LoaderMatrix({ label = "Working" }: { label?: string }) {
  const cells = [];
  for (let row = 0; row < 5; row++) {
    for (let col = 0; col < 5; col++) {
      const i = row * 5 + col;
      const cx = 3 + col * 4.5;
      const cy = 3 + row * 4.5;
      const inner = row >= 1 && row <= 3 && col >= 1 && col <= 3;
      const delay = inner ? (row + col) * 0.08 : (i % 7) * 0.06;
      cells.push(
        <circle
          key={i}
          className={inner ? "dot dot--inner" : "dot dot--outer"}
          cx={cx}
          cy={cy}
          r={inner ? 1.5 : 1.05}
          style={{ animationDelay: `${delay}s` }}
        />,
      );
    }
  }
  return (
    <span className="loader-wrap" aria-live="polite" aria-busy="true">
      <svg
        width="28"
        height="28"
        viewBox="0 0 25 25"
        xmlns="http://www.w3.org/2000/svg"
        className="matrix-svg"
      >
        <title>{label}</title>
        <defs>
          <style>{`
            .matrix-svg .dot--outer { fill: #3a3a3a; }
            .matrix-svg .dot--inner {
              fill: #7f6df2;
              animation: dotPulse 1.1s ease-in-out infinite;
            }
            @keyframes dotPulse {
              0%, 100% { opacity: 0.25; }
              50% { opacity: 1; }
            }
            @media (prefers-reduced-motion: reduce) {
              .matrix-svg .dot--inner { animation: none; opacity: 0.85; }
            }
          `}</style>
        </defs>
        {cells}
      </svg>
      <span>{label}</span>
    </span>
  );
}
