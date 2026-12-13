import React from "react";
import ReactDOM from "react-dom/client";
import { HashRouter, Route, Routes } from "react-router-dom";
import "./index.css";
import Layout from "./components/Layout";
import Home from "./pages/Home";
import Demo from "./pages/Demo";
import Analytics from "./pages/Analytics";
import Method from "./pages/Method";
import Results from "./pages/Results";
import About from "./pages/About";

// HashRouter: GitHub Pages has no server-side routing, so deep links use #/demo etc.
ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <HashRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Home />} />
          <Route path="demo" element={<Demo />} />
          <Route path="analytics" element={<Analytics />} />
          <Route path="method" element={<Method />} />
          <Route path="results" element={<Results />} />
          <Route path="about" element={<About />} />
        </Route>
      </Routes>
    </HashRouter>
  </React.StrictMode>,
);
