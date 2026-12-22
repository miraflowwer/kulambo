import { Component, type ReactNode } from "react";
import { Notice } from "./Notice.tsx";

interface State {
  failed: boolean;
}

/** Keeps a fault inside one view, so the navigation and archive warning stay on screen. */
export class ViewErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { failed: false };

  static getDerivedStateFromError(): State {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <Notice tone="bad" title="This view could not be shown" role="alert">
        <p>The other views still work. Try this one again, or reload the page.</p>
        <button type="button" className="button" onClick={() => this.setState({ failed: false })}>
          Try again
        </button>
      </Notice>
    );
  }
}
