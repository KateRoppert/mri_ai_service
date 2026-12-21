/**
 * Окружение для тестов рендера.
 *
 * antd опирается на браузерные API, которых в jsdom нет. Без заглушек
 * компонент падает на монтировании ещё до того, как доберётся до
 * проверяемой логики, и тест сообщал бы не о том.
 */
if (typeof window !== 'undefined') {
  if (!window.matchMedia) {
    window.matchMedia = (query) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener() {},
      removeListener() {},
      addEventListener() {},
      removeEventListener() {},
      dispatchEvent: () => false,
    });
  }

  if (!window.ResizeObserver) {
    window.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    };
  }

  // NiiVue рисует в canvas через WebGL; в тестах холст не нужен, но antd и
  // сам компонент обращаются к контексту при монтировании.
  if (!HTMLCanvasElement.prototype.getContext) {
    HTMLCanvasElement.prototype.getContext = () => null;
  }
}
