import { createElement } from "@asymmetric-effort/specifyjs";

export function Footer() {
  return (
    <footer className="footer">
      <div className="footer-inner">
        <span>v0.1.10 | MIT License &copy; 2026 Asymmetric Effort, LLC</span>
        <div className="footer-links">
          <a href="https://github.com/asymmetric-effort/datascience" target="_blank" rel="noopener noreferrer">GitHub</a>
          <a href="https://github.com/asymmetric-effort/datascience/blob/main/SECURITY.md" target="_blank" rel="noopener noreferrer">Security</a>
          <a href="https://github.com/asymmetric-effort/datascience/blob/main/CONTRIBUTING.md" target="_blank" rel="noopener noreferrer">Contributing</a>
        </div>
      </div>
    </footer>
  );
}
