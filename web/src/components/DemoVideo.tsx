import { Play, X } from "lucide-react";
import { type CSSProperties, useCallback, useEffect, useRef, useState } from "react";
import demo from "../data/demo.json";
import { useLazyResource } from "../hooks/useLazyResource.ts";
import { formatClock } from "../lib/format.ts";
import { Disclosure } from "./ui/Disclosure.tsx";

const DEMO_URL = `${import.meta.env.BASE_URL}demo/`;
const POSTER_URL = `${DEMO_URL}poster.jpg`;
/** Phones in either orientation, where the inline player is too small to read. Mirrored in index.css. */
const SMALL_SCREEN = "(max-width: 40rem), (max-height: 30rem)";

/** Fetched whole because the host ignores range requests, which seeking and Safari playback both need. */
async function loadVideo(): Promise<string> {
  const response = await fetch(`${DEMO_URL}kulambo-demo.mp4`);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return URL.createObjectURL(await response.blob());
}

function chapterAt(time: number): string | null {
  return demo.chapters.filter(({ start }) => time >= start).at(-1)?.label ?? null;
}

export function DemoVideo() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const startAt = useRef(0);
  const { status, data: source, load } = useLazyResource(loadVideo);
  const [chapter, setChapter] = useState<string | null>(null);

  const [time, setTime] = useState(0);
  const [theater, setTheater] = useState(false);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    if (theater) dialogRef.current?.showModal();
  }, [theater]);

  useEffect(() => () => void (source && URL.revokeObjectURL(source)), [source]);

  const playFrom = useCallback(
    (time: number) => {
      const video = videoRef.current;
      startAt.current = time;
      if (!theater && window.matchMedia(SMALL_SCREEN).matches) {
        // The dialog's own video starts from startAt once it has loaded.
        setTheater(true);
        load();
        return;
      }
      if (!source || !video) {
        load();
        return;
      }
      video.currentTime = time;
      // Rejected only when the browser wants a direct press, and the native controls offer one.
      video.play().catch(() => undefined);
    },
    [source, load, theater]
  );

  const handleReady = () => {
    // On a phone the inline player only shows the poster; starting it would reopen the dialog just closed.
    if (!theater && window.matchMedia(SMALL_SCREEN).matches) return;
    playFrom(startAt.current);
    videoRef.current?.focus({ preventScroll: true });
  };

  const video = (
    <video
      ref={videoRef}
      src={source ?? undefined}
      poster={POSTER_URL}
      width={1920}
      height={1080}
      controls={source !== null && (theater || !window.matchMedia(SMALL_SCREEN).matches)}
      playsInline
      aria-label="Narrated demo of the site, with subtitles"
      onLoadedMetadata={handleReady}
      onTimeUpdate={(event) => {
        setTime(event.currentTarget.currentTime);
        setChapter(chapterAt(event.currentTarget.currentTime));
      }}
    />
  );

  return (
    <section className="demo" aria-labelledby="demo-heading">
      <h2 id="demo-heading" className="sr-only">
        Demo video
      </h2>
      <div className="demo-player">
        {theater ? <img src={POSTER_URL} alt="" width={1920} height={1080} /> : video}
        {!theater && (
          <button
            type="button"
            className="demo-play"
            data-loaded={source ? "" : undefined}
            aria-disabled={status === "loading"}
            onClick={() => status !== "loading" && playFrom(0)}
          >
            <span className="button button-primary button-large play-disc">
              <Play size={20} fill="currentColor" aria-hidden="true" />
              <span role="status">
                {status === "loading" ? "Loading" : status === "error" ? "Could not load. Try again" : "Watch the demo"}
              </span>
              {status === "idle" && <span className="demo-length">{formatClock(demo.duration)}</span>}
            </span>
          </button>
        )}
      </div>

      <ol role="list" className="demo-chapters panel">
        {demo.chapters.map(({ label, start }, i) => {
          const end = demo.chapters[i + 1]?.start ?? demo.duration;
          const played = Math.min(1, Math.max(0, (time - start) / (end - start)));
          return (
            <li
              key={label}
              data-active={label === chapter ? "" : undefined}
              style={{ "--played": played } as CSSProperties}
            >
              <button
                type="button"
                aria-current={label === chapter ? "true" : undefined}
                onClick={() => playFrom(start)}
              >
                <span className="demo-chapter-head">
                  <strong>{label}</strong>
                  <span className="demo-time">
                    <span className="sr-only">Play from </span>
                    {formatClock(start)}
                  </span>
                </span>
              </button>
            </li>
          );
        })}
      </ol>

      {theater && (
        <dialog
          ref={dialogRef}
          className="demo-theater"
          aria-label="Demo video"
          onClose={() => {
            startAt.current = 0;
            setTheater(false);
          }}
        >
          <button type="button" className="demo-close" onClick={() => dialogRef.current?.close()}>
            <X size={24} aria-hidden="true" />
            <span className="sr-only">Close video</span>
          </button>
          {video}
          <p role="status" className="demo-theater-status">
            {status === "loading" ? "Loading" : ""}
          </p>
          {status === "error" && (
            <button type="button" className="button button-primary" onClick={load}>
              Could not load. Try again
            </button>
          )}
        </dialog>
      )}

      <div className="demo-text">
        <Disclosure label="Read the demo as text" hint="Everything the narration says.">
          <ol className="steps">
            {demo.captions.map((caption: string) => (
              <li key={caption}>{caption}</li>
            ))}
          </ol>
        </Disclosure>
      </div>
    </section>
  );
}
