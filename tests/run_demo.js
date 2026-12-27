/* Runs the network of docs/demo.js outside a browser and writes the map as raw 32-bit numbers. */
const fs = require("fs"), vm = require("vm");
const place = process.argv[2], page = {
  atob, Uint8Array, Int8Array, Uint16Array, Float32Array, performance, window: {}, document: {}, $: () => null,
  IntersectionObserver: class { observe() { } }
};
vm.createContext(page);
vm.runInContext(fs.readFileSync("docs/demo.js", "utf8") + `
  let data; Demo.waiting[${place} - 1] = d => { data = d; };
  function start(network, place) {
    vmRun(network); vmRun(place);
    engine();
    onmessage({ data: { layers: Demo.net.layers.map(l => ({ shape: l.shape, w: bytes(l.w), b: bytes(l.b) })) } });
    onmessage({ data: { input: new Int8Array(bytes(data.input).buffer), size: Demo.net.show + 2 * Demo.net.edge } });
  }`, Object.assign(page, {
  vmRun: text => vm.runInContext(text, page),
  postMessage: ({ map }) => process.stdout.write(Buffer.from(map.buffer))
}));
page.network = fs.readFileSync("docs/data/network.js", "utf8");
page.place = fs.readFileSync(`docs/data/place${place}.js`, "utf8");
vm.runInContext("start(network, place)", page);
