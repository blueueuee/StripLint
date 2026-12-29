import { useEffect } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { EnginePage } from "@/pages/EnginePage";
import { LandingPage } from "@/pages/LandingPage";

function ScrollToTopOnRouteChange() {
  const { pathname } = useLocation();

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: "auto" });
  }, [pathname]);

  return null;
}

export function App() {
  return (
    <BrowserRouter>
      <ScrollToTopOnRouteChange />
      <ErrorBoundary
        fallbackTitle="StripLint encountered a display error"
        fallbackMessage="An unexpected error interrupted this screen. Reset the view to recover or reload the page."
      >
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/engine" element={<EnginePage />} />
          <Route path="/engine/*" element={<EnginePage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </ErrorBoundary>
    </BrowserRouter>
  );
}

export default App;
