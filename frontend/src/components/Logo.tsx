export function Logo({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 64 64" className={className} aria-hidden>
      <rect width="64" height="64" rx="14" fill="#1f3157" />
      <g transform="translate(12 14)">
        {[0, 14, 28].map((x) => <rect key={`a${x}`} x={x} y={0} width="10" height="10" rx="2" fill="#8fa9d8" />)}
        <rect x="0" y="13" width="10" height="10" rx="2" fill="#8fa9d8" />
        <rect x="14" y="13" width="10" height="10" rx="2" fill="none" stroke="#e58a6c" strokeWidth="2" strokeDasharray="3 2" />
        <rect x="28" y="13" width="10" height="10" rx="2" fill="#8fa9d8" />
        {[0, 14].map((x) => <rect key={`c${x}`} x={x} y={26} width="10" height="10" rx="2" fill="#8fa9d8" />)}
        <rect x="28" y="26" width="10" height="10" rx="2" fill="#5fc3ad" />
      </g>
    </svg>
  );
}
