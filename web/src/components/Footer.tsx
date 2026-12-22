const REPOSITORY = "https://github.com/miraflowwer/kulambo";

export function Footer() {
  return (
    <footer className="site-footer">
      <div className="container footer-grid">
        <section>
          <h2>Dengue and population data</h2>
          <p>
            UPRI-NOAH v1.1.0 (Pelitro et al., 2026),{" "}
            <a href="https://doi.org/10.5281/zenodo.21978184">doi:10.5281/zenodo.21978184</a>, Project NOAH Open Data
            License (ODC-ODbL v1.0). Population from the PSA 2024 census, PSGC 2Q 2026.
          </p>
        </section>
        <section>
          <h2>Weather data</h2>
          <p>
            <a href="https://open-meteo.com/">Weather data by Open-Meteo.com</a> (Copernicus C3S, ERA5-Land) and NASA
            IMERG rainfall within UPRI-NOAH v1.1.0.
          </p>
        </section>
        <section>
          <h2>About this prototype</h2>
          <p>
            Independent research, not an official Quezon City service. Everything runs in your browser and nothing you
            enter is uploaded. Code is MIT, documents are CC-BY-4.0.{" "}
            <a href={REPOSITORY}>Source, paper, and limitations</a>
          </p>
        </section>
      </div>
    </footer>
  );
}
