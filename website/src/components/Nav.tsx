import { createElement, useState, Link, useRouter } from "@asymmetric-effort/specifyjs";

export function Nav() {
  const { pathname } = useRouter();
  const [menuOpen, setMenuOpen] = useState(false);

  const closeMenu = () => setMenuOpen(false);

  return (
    <nav className="nav">
      <div className="nav-inner">
        <Link to="/" className="nav-brand" onClick={closeMenu}>
          <img src="/docs/img/logo.png" alt="datascience.asymmetric-effort.com logo" width="28" height="28" />
          <span className="nav-brand-text">
            <span style={{ color: 'var(--primary)' }}>Data</span>
            <span style={{ color: 'var(--text)' }}>Science</span>
          </span>
        </Link>
        <button
          className="nav-toggle"
          onClick={() => setMenuOpen(!menuOpen)}
          aria-label="Toggle navigation menu"
          aria-expanded={menuOpen ? "true" : "false"}
        >
          {menuOpen ? "\u2715" : "\u2630"}
        </button>
        <div className={menuOpen ? "nav-links nav-links-open" : "nav-links"}>
          <Link to="/" className={pathname === "/" ? "active" : ""} onClick={closeMenu}>Home</Link>
          <Link to="/docs" className={pathname === "/docs" ? "active" : ""} onClick={closeMenu}>Docs</Link>
          <Link to="/tutorials" className={pathname === "/tutorials" ? "active" : ""} onClick={closeMenu}>Tutorials</Link>
          <Link to="/api" className={pathname === "/api" ? "active" : ""} onClick={closeMenu}>API</Link>
          <Link to="/libraries" className={pathname === "/libraries" ? "active" : ""} onClick={closeMenu}>Libraries</Link>
        </div>
      </div>
    </nav>
  );
}
