export function Footer() {
  return (
    <footer className="site-footer">
      <div className="container footer-grid">
        <div>
          <div className="footer-heading">Surveillance &amp; demographic attribution</div>
          <div>
            UPRI-NOAH v1.1.0 (Pelitro et al., 2026,{" "}
            <a
              className="footer-link"
              href="https://doi.org/10.5281/zenodo.21978184"
              target="_blank"
              rel="noreferrer"
            >
              doi:10.5281/zenodo.21978184
            </a>
            , Project NOAH Open Data License / ODC-ODbL v1.0). PSA 2024 POPCEN / PSGC 2Q 2026 (Quezon City:{" "}
            <span className="tabular">3,084,270</span> residents, <span className="tabular">142</span> barangays).
          </div>
        </div>
        <div>
          <div className="footer-heading">Meteorological attribution</div>
          <div>
            <a className="footer-link" href="https://open-meteo.com/" target="_blank" rel="noreferrer">
              Weather data by Open-Meteo.com
            </a>{" "}
            (Copernicus C3S / ERA5-Land reanalysis) and NASA IMERG precipitation covariates inside UPRI-NOAH v1.1.0.
          </div>
        </div>
        <div>
          <div className="footer-heading">License boundaries &amp; runtime</div>
          <div>
            Source code: MIT. Original docs: CC-BY-4.0. Zero backend servers, zero external LLM API calls. Raw and
            annual 142-barangay ODC-ODbL tables are never bundled here and are loaded locally in-browser only.
          </div>
        </div>
      </div>
    </footer>
  );
}
