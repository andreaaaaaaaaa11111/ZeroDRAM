R"page(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>ZeroDRAM</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='3.5' fill='%2322604a'/%3E%3Cpath fill='%23f0c25c' d='M3 3h2.600v2.600H3zM6.700 6.700h2.600v2.600H6.700zM10.400 3H13v2.600h-2.600zM3 10.400h2.600V13H3z'/%3E%3Cpath fill='%235d8f7c' d='M6.700 3h2.600v2.600H6.700zM3 6.700h2.600v2.600H3zM10.400 6.700H13v2.600h-2.600zM6.700 10.400h2.600V13H6.700zM10.400 10.400H13V13h-2.600z'/%3E%3C/svg%3E">
<style>
:root {
  color-scheme: light;
  --board: #faf8f3; --panel: #f4f1e9; --box: #ffffff; --chip: #ebe7dc; --line: #dfd9cb; --ink: #24221d; --dim: #6b665a;
  --accent: #22604a; --on: #ffffff; --lit: #c08a2b; --cell: #e2dccd; --hot: #4a2c00; --bad: #a3372b; --good: #22604a;
  --shade: 0 1px 2px #3b34200f, 0 8px 28px #3b342014;
  --rules: #8a8474; --brief: #c08a2b; --papers: #3a72b0; --yours: #22604a; --theirs: #7fb79f; --thoughts: #9a5f9e;
  --mono: ui-monospace, "SF Mono", "Cascadia Mono", "JetBrains Mono", Menlo, Consolas, monospace;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans", sans-serif;
  --serif: ui-serif, "New York", "Iowan Old Style", Charter, "Source Serif 4", "Noto Serif", Georgia, serif;
}
:root[data-look=dark] {
  color-scheme: dark;
  --board: #262523; --panel: #1f1e1c; --box: #31302d; --chip: #3a3834; --line: #45423c; --ink: #edeae3; --dim: #aaa498;
  --accent: #8bcbb0; --on: #10271d; --lit: #d9a441; --cell: #3b3934; --hot: #fff1c9; --bad: #f0998b; --good: #8bcbb0;
  --shade: 0 1px 2px #0003, 0 8px 28px #0005;
  --rules: #a39c8c; --brief: #d9a441; --papers: #6f9fdc; --yours: #8bcbb0; --theirs: #4f8a72; --thoughts: #c58bca;
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body { margin: 0; background: var(--board); color: var(--ink); font: 15px/1.5 var(--sans); overflow: hidden; }
button, input, textarea, select { font: inherit; color: inherit; }
button { background: none; border: 0; padding: 0; cursor: pointer; border-radius: 9px; }
button:disabled { opacity: .45; cursor: default; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
a { color: inherit; text-decoration-color: var(--dim); text-underline-offset: 2px; }
svg.i { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round;
  stroke-linejoin: round; flex: none; display: block; }
.icon { display: inline-grid; place-items: center; width: 34px; height: 34px; color: var(--dim); flex: none; }
.icon:hover:not(:disabled), .icon[aria-pressed=true] { background: var(--chip); color: var(--ink); }
.small { font-size: 13px; color: var(--dim); line-height: 1.45; }
.num { font-variant-numeric: tabular-nums; }
.grow { flex: 1; min-width: 0; }
[hidden] { display: none !important; }

#app { display: flex; height: 100dvh; }
#side, #engine { background: var(--panel); display: flex; flex-direction: column; flex: none; min-height: 0; }
#side { width: 268px; border-right: 1px solid var(--line); }
#engine { width: 312px; border-left: 1px solid var(--line); overflow-y: auto; }
#app.noside #side, #app.noengine #engine { display: none; }
main { flex: 1; min-width: 0; display: flex; flex-direction: column; position: relative; }

#side > header { display: flex; align-items: center; gap: 9px; padding: 12px 10px 10px 16px; }
#side > header b { font: 600 19px var(--serif); letter-spacing: -.01em; }
.logo { width: 20px; height: 20px; flex: none; }
.entry { display: flex; align-items: center; gap: 10px; margin: 0 8px 2px; padding: 7px 10px; text-align: left; }
.entry:hover, .entry.now { background: var(--chip); }
.entry .num { margin-left: auto; font-size: 12.5px; color: var(--dim); }
#find { margin: 8px 12px 4px; padding: 6px 11px; border: 1px solid var(--line); border-radius: 9px; background: none; font-size: 14px; }
#talks { flex: 1; overflow-y: auto; padding: 2px 8px 12px; }
#talks h2 { font: 500 12px var(--sans); color: var(--dim); margin: 14px 10px 4px; }
.talk { display: flex; align-items: center; border-radius: 9px; }
.talk > button:first-child { flex: 1; min-width: 0; text-align: left; padding: 6px 10px; font-size: 14px; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.talk > input { padding: 5px 9px; border: 1px solid var(--accent); border-radius: 9px; background: var(--box); font-size: 14px; }
.talk:hover, .talk.now { background: var(--chip); }
.talk .icon { width: 26px; height: 28px; display: none; }
.talk:hover .icon, .talk:focus-within .icon { display: inline-grid; }
.talk svg.i { width: 15px; height: 15px; }
#side > footer { display: flex; align-items: center; gap: 2px; padding: 8px 10px; border-top: 1px solid var(--line); }
#side > footer .small { padding-right: 6px; }

#bar { display: flex; align-items: center; gap: 4px; padding: 9px 12px; min-height: 52px; }
#title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 14px; color: var(--dim); padding: 0 6px; }
#used { display: flex; align-items: center; gap: 7px; height: 34px; padding: 0 10px; font-size: 13px; color: var(--dim); white-space: nowrap; }
#used:hover, #used[aria-pressed=true] { background: var(--chip); color: var(--ink); }

#log { flex: 1; overflow-y: auto; padding: 8px 22px 28px; scroll-behavior: auto; overflow-anchor: none; }
.m, .shop { max-width: 740px; margin: 0 auto; }
.m.user { display: flex; flex-direction: column; align-items: flex-end; padding: 20px 0 4px; }
.m.user .said { background: var(--chip); padding: 10px 16px; border-radius: 18px; max-width: 86%; white-space: pre-wrap;
  overflow-wrap: anywhere; }
.m.user textarea.said { width: 100%; max-width: 100%; border: 1px solid var(--accent); background: var(--box); resize: vertical; outline: 0; }
.m.assistant { padding: 12px 0 6px; }
.m.user.waits .said, .m.user.waits .files { opacity: .55; } .m.user.waits .tools { opacity: 1; align-items: center; }
.tools { display: flex; align-items: center; flex-wrap: wrap; gap: 1px; min-height: 30px; margin-top: 4px; }
.tools .icon { width: 28px; height: 28px; }
.tools svg.i { width: 15px; height: 15px; }
.tools .small { margin-left: 8px; } .tools .busy { margin-left: 0; }
.m .tools { opacity: 0; transition: opacity .15s; }
.m:hover .tools, .m:focus-within .tools, .m:last-child .tools, .m .tools.many { opacity: 1; }
.which { display: inline-flex; align-items: center; font-size: 12.5px; color: var(--dim); font-variant-numeric: tabular-nums; }
.which .icon { width: 22px; }
.files { display: flex; flex-wrap: wrap; gap: 8px; }
.file { display: flex; align-items: center; gap: 10px; border: 1px solid var(--line); border-radius: 12px; padding: 7px 8px 7px 11px;
  background: var(--box); max-width: 270px; text-align: left; }
.file b { display: block; font-weight: 500; font-size: 13.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.file .small { display: block; font-size: 12px; }
.file svg.i { color: var(--dim); }
.file img { width: 38px; height: 38px; object-fit: cover; border-radius: 7px; margin: -2px 0 -2px -4px; }
.file .icon { width: 24px; height: 24px; }
.file .icon svg.i { width: 14px; height: 14px; }
.file .track { margin-top: 5px; }
.file.bad { border-color: var(--bad); } .file.bad .small { color: var(--bad); }
button.file:hover { border-color: var(--dim); }
.m .files { margin-bottom: 8px; justify-content: flex-end; }
.given { display: block; margin: 6px 0 0 auto; color: var(--dim); }
.problem { color: var(--bad); font-size: 14px; margin: 6px 0; }
.wait { display: grid; gap: 7px; max-width: 320px; padding: 10px 0; }
.track { height: 4px; border-radius: 2px; background: var(--cell); overflow: hidden; }
.track i { display: block; height: 100%; width: 0; background: var(--accent); transition: width .3s; }
.track.busy i { width: 34%; animation: slide 1.3s ease-in-out infinite alternate; }
/* the logo at work: its cells shrink to dots, make a quarter turn and open again */
.spin { --s: 20px; display: inline-grid; grid-template-columns: repeat(3, 1fr); gap: calc(var(--s) * .05); padding: calc(var(--s) * .025);
  width: var(--s); height: var(--s); flex: none; animation: turn 5.6s infinite; }
.spin i { border-radius: 24%; background: var(--cell); animation: draw 1.4s ease-in-out infinite; }
.spin i:nth-child(odd):not(:last-child) { background: var(--lit); }
.spin i:nth-child(even) { animation-delay: .05s; } .spin i:nth-child(5) { animation-delay: .1s; }
@keyframes draw { 0%, 10%, 90%, 100% { transform: none; } 50% { transform: scale(.42); } }
@keyframes turn {
  0%, 3% { transform: rotate(0deg); animation-timing-function: cubic-bezier(.6, 0, .9, .5); } 12.5% { transform: rotate(45deg) scale(.82); animation-timing-function: cubic-bezier(.1, .5, .4, 1); }
  22%, 28% { transform: rotate(90deg); animation-timing-function: cubic-bezier(.6, 0, .9, .5); } 37.5% { transform: rotate(135deg) scale(.82); animation-timing-function: cubic-bezier(.1, .5, .4, 1); }
  47%, 53% { transform: rotate(180deg); animation-timing-function: cubic-bezier(.6, 0, .9, .5); } 62.5% { transform: rotate(225deg) scale(.82); animation-timing-function: cubic-bezier(.1, .5, .4, 1); }
  72%, 78% { transform: rotate(270deg); animation-timing-function: cubic-bezier(.6, 0, .9, .5); } 87.5% { transform: rotate(315deg) scale(.82); animation-timing-function: cubic-bezier(.1, .5, .4, 1); }
  97%, 100% { transform: rotate(360deg); }
}
.busy { display: inline-flex; align-items: center; gap: 11px; padding: 5px 0; }
.busy > span:last-child { animation: come .5s 1.2s both; }
@keyframes come { from { opacity: 0; } }
@keyframes slide { from { transform: translateX(-20%); } to { transform: translateX(215%); } }
@media (prefers-reduced-motion: reduce) { *, .spin i, .track.busy i, .busy > span:last-child { animation: none; transition: none !important; } }

details.thoughts { border-left: 2px solid var(--line); padding: 1px 0 1px 14px; margin: 4px 0 12px; color: var(--dim); }
details.thoughts .text { font: 14.5px/1.6 var(--sans); }
details.thoughts summary { cursor: pointer; font-size: 14px; }

.text { overflow-wrap: anywhere; font: 16.5px/1.65 var(--serif); }
.text > :first-child { margin-top: 0; } .text > :last-child { margin-bottom: 0; }
.text p, .text li { white-space: pre-line; } .text p { margin: .75em 0; }
.text h1, .text h2, .text h3, .text h4 { line-height: 1.3; margin: 1.3em 0 .5em; font-weight: 650; }
.text h1 { font-size: 1.36em; } .text h2 { font-size: 1.2em; } .text h3 { font-size: 1.07em; } .text h4 { font-size: 1em; }
.text ul, .text ol { padding-left: 1.6em; margin: .6em 0; } .text li { margin: .25em 0; }
.text li > p { margin: .4em 0; } .text li::marker { color: var(--dim); }
.text blockquote { margin: .8em 0; padding: 0 0 0 14px; border-left: 3px solid var(--line); color: var(--dim); }
.text hr { border: 0; border-top: 1px solid var(--line); margin: 1.4em 0; }
.text code { font: .84em var(--mono); background: var(--chip); padding: .15em .38em; border-radius: 5px; }
.scroll { overflow-x: auto; margin: .9em 0; }
.text table { border-collapse: collapse; font: 14.5px/1.5 var(--sans); font-variant-numeric: tabular-nums; overflow-wrap: break-word; }
.text th, .text td { border-bottom: 1px solid var(--line); padding: 7px 16px 7px 0; text-align: left; vertical-align: top; }
.text tr:last-child > td { border-bottom: 0; } .text .long { min-width: 9.5em; }
.text th { font-weight: 600; } .text .right { text-align: right; } .text .center { text-align: center; }
.code { background: var(--box); border: 1px solid var(--line); border-radius: 12px; margin: .9em 0; overflow: hidden; }
.code > div { display: flex; align-items: center; padding: 2px 4px 0 14px; font: 12.5px var(--sans); color: var(--dim); }
.code iframe { display: block; width: 100%; height: 420px; min-height: 120px; border: 0; border-top: 1px solid var(--line); background: #fff; resize: vertical; }
.view { padding: 3px 9px; border-radius: 8px; font-size: 12.5px; color: var(--accent); font-weight: 500; }
.view:hover { background: var(--chip); }
.code pre { margin: 0; padding: 6px 14px 13px; overflow-x: auto; }
.code code { background: none; padding: 0; font: 13px/1.6 var(--mono); }
.code .k { color: var(--accent); font-weight: 600; } .code .s { color: var(--good); } .code .n { color: var(--lit); }
.code .c { color: var(--dim); font-style: italic; }
:root[data-look=light] .code .s { color: #8a4b12; } :root[data-look=light] .code .n { color: #2f4f86; }
math { font: 1.08em "STIX Two Math", "Cambria Math", "Latin Modern Math", "Noto Sans Math", math; }
math[display=block] { margin: .8em 0; overflow-x: auto; overflow-y: hidden; }

/* nothing written yet: the question stands in the middle */
main.empty { justify-content: center; }
main.empty #bar { position: absolute; inset: 0 0 auto; }
main.empty #log { flex: none; overflow: visible; padding-bottom: 26px; }
main:not(.empty) #ideas, main.models #ask, main.models #hint { display: none; }
main.empty #hint { position: absolute; inset: auto 0 0; }
#start { text-align: center; }
#start h1 { font: 400 clamp(27px, 4vw, 38px)/1.2 var(--serif); letter-spacing: -.015em; margin: 0; display: flex; align-items: center;
  justify-content: center; gap: 14px; text-wrap: balance; }
#start .logo { width: 28px; height: 28px; }
#start p { margin: 10px 0 0; }
#start .spin { --s: 54px; display: grid; margin: 0 auto 24px; }
.say { display: grid; justify-content: center; }
.say span { grid-area: 1 / 1; animation: say 10.5s infinite both; }
.say span:nth-child(2) { animation-delay: 3.5s; } .say span:nth-child(3) { animation-delay: 7s; }
.say span:only-child { animation: none; }
@keyframes say { 0% { opacity: 0; } 4%, 30% { opacity: 1; } 34%, 100% { opacity: 0; } }
@media (prefers-reduced-motion: reduce) { .say span { animation: none; } .say span:not(:first-child) { display: none; } }
#ideas { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; padding: 16px 20px 9vh; }
#ideas button { border: 1px solid var(--line); padding: 6px 13px; font-size: 14px; color: var(--dim); }
#ideas button:hover { background: var(--chip); color: var(--ink); }

#ask { max-width: 768px; width: calc(100% - 32px); margin: 0 auto; background: var(--box); border: 1px solid var(--line);
  border-radius: 20px; padding: 10px; box-shadow: var(--shade); }
#ask:focus-within { border-color: color-mix(in srgb, var(--dim) 55%, var(--line)); }
#ask.drop { outline: 2px dashed var(--accent); outline-offset: 3px; }
#text { display: block; width: 100%; resize: none; border: 0; outline: 0; background: none; padding: 5px 8px 10px;
  max-height: 38dvh; font-size: 16px; line-height: 1.5; }
#text::placeholder { color: var(--dim); }
#ask .files:not(:empty) { padding: 2px 4px 10px; }
#ask .row { display: flex; align-items: center; gap: 2px; }
.pill { display: inline-flex; align-items: center; gap: 6px; height: 34px; padding: 0 10px; font-size: 13.5px; color: var(--dim);
  white-space: nowrap; min-width: 0; }
.pill:hover { background: var(--chip); color: var(--ink); }
.pill[aria-pressed=true] { color: var(--accent); }
.pill svg.i { width: 16px; height: 16px; }
#model span { overflow: hidden; text-overflow: ellipsis; max-width: 240px; }
#model svg.i { width: 13px; height: 13px; }
#room .ring { width: 17px; height: 17px; transform: rotate(-90deg); }
#room circle { fill: none; stroke: var(--cell); stroke-width: 3.2; } #room circle + circle { stroke: var(--accent); transition: stroke-dasharray .4s; }
#room.works .ring { animation: turn 1.6s linear infinite; }
@keyframes turn { to { transform: rotate(270deg); } }
.space { padding: 10px 12px 12px; display: grid; gap: 12px; font-size: 14px; }
.space header { display: flex; align-items: baseline; gap: 10px; } .space header b { flex: 1; font-size: 14.5px; }
.space .stack { position: relative; display: flex; gap: 2px; height: 10px; border-radius: 5px; overflow: hidden; background: var(--cell); }
.space .stack i { display: block; height: 100%; min-width: 2px; } .space .stack .edge { position: absolute; width: 2px; background: var(--ink); opacity: .55; }
.space dl { display: grid; grid-template-columns: auto 1fr auto auto; gap: 5px 9px; align-items: center; margin: 0; }
.space dt { display: contents; } .space dt i { width: 10px; height: 10px; border-radius: 3px; background: var(--cell); }
.space dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; } .space dd + dd { color: var(--dim); min-width: 44px; }
.space label { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.space p { margin: 0; }
.menu .space button.main { justify-content: center; text-align: center; }
.space .rules { background: var(--rules); }
.space .brief { background: var(--brief); }
.space .papers { background: var(--papers); }
.space .yours { background: var(--yours); }
.space .theirs { background: var(--theirs); }
.space .thoughts { background: var(--thoughts); }
details.brief { max-width: 740px; margin: 6px auto 14px; border-block: 1px solid var(--line); padding: 9px 2px; color: var(--dim); }
details.brief summary { cursor: pointer; display: flex; align-items: center; gap: 9px; font-size: 13px; line-height: 1.45; } details.brief summary svg.i { width: 16px; height: 16px; flex: none; color: var(--brief); }
details.brief .text { font: 14.5px/1.6 var(--sans); padding: 8px 0 4px; }
#pressing { display: flex; max-width: 740px; margin: 10px auto 18px; } #pressing > span:nth-child(2) { animation: none; }
#go { width: 34px; height: 34px; background: var(--accent); color: var(--on); display: grid; place-items: center;
  border-radius: 10px; margin-left: 6px; flex: none; }
#go:disabled { background: var(--chip); color: var(--dim); opacity: 1; }
#hint { text-align: center; padding: 7px 16px 10px; margin: 0; font-size: 12px; }

.menu { position: fixed; z-index: 6; background: var(--box); border: 1px solid var(--line); border-radius: 14px; padding: 6px;
  box-shadow: var(--shade); width: min(330px, calc(100vw - 24px)); max-height: 60dvh; overflow-y: auto; }
.menu button { display: flex; align-items: center; gap: 10px; width: 100%; text-align: left; padding: 8px 10px; }
.menu button:hover:not(:disabled) { background: var(--chip); }
.menu b { display: block; font-weight: 500; overflow-wrap: anywhere; }
.menu hr { border: 0; border-top: 1px solid var(--line); margin: 6px 4px; }
.menu svg.i { width: 16px; height: 16px; color: var(--accent); }

.shop { padding: 10px 0 30px; }
.shop h1 { font: 400 30px/1.2 var(--serif); letter-spacing: -.01em; margin: 0 0 6px; }
.shop h2 { font: 500 13px var(--sans); color: var(--dim); margin: 28px 0 0; }
.card { display: flex; gap: 18px; align-items: flex-start; padding: 18px 0; border-bottom: 1px solid var(--line); }
.card h3 { font: 600 16px var(--sans); margin: 0; display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; overflow-wrap: anywhere; }
.card p { margin: 4px 0 0; }
.card .track { margin: 12px 0 4px; }
.card .acts { display: flex; align-items: center; gap: 4px; flex: none; }
.main, .plain { padding: 7px 15px; border-radius: 10px; font-weight: 500; white-space: nowrap; }
.main { background: var(--accent); color: var(--on); }
.plain { border: 1px solid var(--line); }
.plain:hover:not(:disabled) { background: var(--chip); }
#version { text-decoration: none; }
#version:hover { text-decoration: underline; }
.advised { color: var(--accent); font-size: 13px; font-weight: 500; }
.using { display: flex; align-items: center; gap: 6px; color: var(--accent); font-size: 14px; padding: 7px 4px; }

#engine > header { display: flex; align-items: center; padding: 9px 9px 2px 18px; font-weight: 600; min-height: 52px; }
#engine section { padding: 12px 18px 16px; border-bottom: 1px solid var(--line); display: grid; gap: 8px; }
#engine section:last-child { border: 0; }
#engine h3 { margin: 0; font: 500 14px var(--sans); display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
#engine h3 .num { font-size: 13px; color: var(--dim); }
.big { font: 400 32px/1.05 var(--serif); letter-spacing: -.02em; }
.big small { font: 14px var(--sans); letter-spacing: 0; color: var(--dim); }
.bar { height: 8px; background: var(--cell); border-radius: 3px; position: relative; }
.bar i { position: absolute; inset: 0 auto 0 0; background: var(--lit); border-radius: 3px; transition: width .4s; }
.bar u { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--ink); }
input[type=range] { width: 100%; height: 22px; margin: 0; background: none; appearance: none; -webkit-appearance: none; cursor: pointer; }
input[type=range]::-webkit-slider-runnable-track { height: 4px; border-radius: 2px; background: var(--cell); }
input[type=range]::-moz-range-track { height: 4px; border-radius: 2px; background: var(--cell); }
input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 16px; height: 16px; margin-top: -6px; border-radius: 50%; background: var(--accent); }
input[type=range]::-moz-range-thumb { width: 16px; height: 16px; border: 0; border-radius: 50%; background: var(--accent); }
.ends { display: flex; justify-content: space-between; font-size: 12.5px; color: var(--dim); }
#map { width: 100%; display: block; image-rendering: pixelated; border-radius: 3px; }
#rate { width: 100%; height: 44px; display: block; }
.facts { display: grid; grid-template-columns: 1fr auto; gap: 4px 12px; font-size: 13.5px; margin: 0; }
.facts select { border: 0; background: none; padding: 0; text-align: right; font: inherit; cursor: pointer; }
.facts dt { color: var(--dim); } .facts dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
.pick { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 2px; padding: 3px; border-radius: 10px; background: var(--chip); }
.pick button { padding: 5px 6px; border-radius: 8px; font-size: 13px; color: var(--dim); }
.pick button[aria-checked=true] { background: var(--box); color: var(--ink); font-weight: 500; box-shadow: 0 1px 2px #0002; }
.link { justify-self: start; color: var(--dim); font-size: 13px; text-decoration: underline; text-underline-offset: 2px; }
.link:hover { color: var(--ink); }

dialog { border: 1px solid var(--line); border-radius: 18px; background: var(--box); color: var(--ink); padding: 0;
  width: min(520px, calc(100vw - 32px)); max-height: 84dvh; box-shadow: var(--shade); }
dialog.wide { width: min(760px, calc(100vw - 32px)); }
dialog::backdrop { background: #1512094d; }
dialog > header { display: flex; align-items: center; padding: 12px 10px 4px 20px; font-weight: 600; overflow-wrap: anywhere; }
dialog > .in { padding: 4px 20px 20px; display: grid; gap: 14px; }
dialog > .in > p { margin: 0; }
dialog label { display: grid; gap: 5px; font-size: 14.5px; }
.address { display: flex; align-items: center; gap: 6px; margin-top: -8px; } .address code { font: 13px var(--mono); user-select: all; overflow-wrap: anywhere; }
.kinds { display: flex; flex-wrap: wrap; gap: 6px; }
.kinds button { padding: 5px 11px; border-radius: 99px; border: 1px solid var(--line); font-size: 13.5px; }
.kinds button:hover { background: var(--chip); }
.kinds button[aria-pressed=true] { background: var(--accent); border-color: var(--accent); color: var(--on); }
.check { display: flex; gap: 8px; align-items: center; margin-top: 14px; font-size: 14px; }
dialog label span { display: flex; justify-content: space-between; }
dialog textarea, dialog input:not([type=range]) { border: 1px solid var(--line); border-radius: 9px; background: var(--board);
  padding: 8px 11px; width: 100%; }
dialog textarea { min-height: 84px; resize: vertical; }
dialog pre { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; font: 13px/1.6 var(--mono); max-height: 60dvh; overflow-y: auto;
  background: var(--board); border-radius: 10px; padding: 12px 14px; }
dialog .acts { display: flex; justify-content: flex-end; gap: 8px; }
dialog form > .main { justify-self: end; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 14px 18px; }
#veil { display: none; position: fixed; inset: 0; background: #15120966; z-index: 4; }

/* in the app for the Mac the page reaches up to the three buttons of the window */
.app #side > header, .app #bar { cursor: default; user-select: none; -webkit-user-select: none; }
.app #side > header { padding-top: 36px; }
.app #app.noside #bar { padding-left: 84px; }
.app.full #side > header { padding-top: 12px; }
.app.full #app.noside #bar { padding-left: 12px; }

@media (max-width: 1120px) {
  #engine { position: fixed; inset: 0 0 0 auto; z-index: 5; max-width: 92vw; box-shadow: var(--shade); }
  #app:not(.noengine) ~ #veil { display: block; }
}
@media (max-width: 760px) {
  #side { position: fixed; inset: 0 auto 0 0; z-index: 5; max-width: 86vw; box-shadow: var(--shade); }
  #app:not(.noside) ~ #veil { display: block; }
  #log { padding: 4px 16px 20px; } #ask { width: calc(100% - 16px); margin-bottom: max(8px, env(safe-area-inset-bottom)); }
  #hint { display: none; }
  .m .tools { opacity: 1; } .talk .icon { display: inline-grid; }
  .pill.words span { display: none; } #model span { max-width: 130px; }
  .card { flex-direction: column; gap: 12px; }
  .app #bar { padding-left: 84px; }
}
</style>
</head>
<body>
<div id="app">
  <nav id="side"></nav>
  <main id="main">
    <header id="bar"></header>
    <div id="log" role="log" tabindex="-1"></div>
    <form id="ask"></form>
    <div id="ideas"></div>
    <p id="hint" class="small"></p>
  </main>
  <aside id="engine"></aside>
</div>
<div id="veil"></div>
<dialog id="box"></dialog>
<script>
'use strict';
// ------------------------------------------------------------------------------------------------------------- language
const WORDS = {
  en: {
    chats: 'Chats', new: 'New chat', find: 'Search chats', today: 'Today', week: 'Last 7 days', older: 'Older', rename: 'Rename',
    remove: 'Delete', export: 'Save as Markdown', look: 'Light or dark', wipe: 'Delete all chats', side: 'Chat list', motor: 'Engine',
    temporary: 'Temporary chat: it is not kept', write: 'Write a message', send: 'Send', stop: 'Stop', broken: 'This document cannot be opened.', attach: 'Add files',
    settings: 'Settings of the answers', think: 'Think first', briefly: 'Think: briefly', deeply: 'Think: in depth', variants: 'Answers at once', hint: 'Everything stays on this computer. Answers can be wrong.',
    waits: 'Waits for the end of the answer', line: 'Send after this answer', copy: 'Copy', copied: 'Copied', again: 'Another answer', aloud: 'Read aloud', edit: 'Edit', before: 'Previous version', next: 'Next version',
    thoughts: 'Thoughts', thinking: 'Thinking', reading: 'Reading the text: {0} of {1} tokens', cut: 'The answer reached its longest length.', halted: 'You stopped this answer.', goon: 'Go on',
    ahead: 'the model reads it: {0}%', known: 'read already', advised: 'Recommended for this computer', rated: 'here about {0} tokens per second', news: 'What is new',
    full: 'The conversation is full. Start a new one, or allow longer ones in the panel of the engine.', cached: '{0} of it are the weights in the cache of the system, which takes them back when it needs room.', tokens: '{0} tokens', speed: '{0} per second', first: 'the first after {0}', found: '{0}% of the experts were in memory',
    model: 'Model', models: 'Models', none: 'No model is open', opening: 'Opening the model', opens: 'Opening {0}', inside: '{0} weights in a file of {1}', lazy: 'Only what is needed comes into memory, the rest waits on the disk', slow: 'The first answer is the slowest one', seek: 'Looking for the right experts', asked: 'Reading the question', search: 'Looking for the right passages', memory: 'Memory of the program',
    of: 'of {0}', limit: 'Limit', automatic: 'Automatic', nolimit: 'no limit', least: 'least {0}', fits: 'With this memory limit a conversation can have {0} tokens. A higher limit allows longer ones.', most: 'all, {0}', close: 'Close', parameters: 'Weights', file: 'File', experts: 'Experts in memory',
    maphint: 'Every row is a layer, every cell an expert. Lit: in memory. Bright: just used.', cell: 'Layer {0}, expert {1}: {2}', here: 'in memory', away: 'on the disk',
    rate: 'Tokens per second', precise: 'more precise', fast: 'faster', trade: 'Precision or speed', tradehint: 'Faster: it mostly uses the group of experts that is in memory already and waits less for the disk. Answers can change a bit.', kept: 'Chats in memory', filed: 'Chats on the disk, encrypted', returned: 'Left to other programs', hits: 'Found in memory',
    read: 'Read from the disk', guesses: 'Right guesses', context: 'Longest conversation', kernels: 'Kernels', licence: 'Licence', origin: 'Original', threads: 'Threads', others: 'For other programs', othershint: 'Programs that know the interface of OpenAI can use the open model at this address.',
    fixed: 'Other computers can reach this server, so its settings are fixed.', busy: 'Possible when no answer is being written.', offline: 'The server does not answer.', system: 'Instruction for the model',
    temperature: 'Temperature', nucleus: 'Top p', candidates: 'Top k', length: 'Longest answer (tokens, empty: no limit)', emoji: 'Emojis in the answers', seed: 'Seed (empty: random)', save: 'Save', key: 'Key of this server', keyhint: 'This server asks for a key.',
    sure: 'Delete all chats on this computer?', billion: '{0} billion', ofweights: '{0} weights', million: '{0} million',

    space: 'Room of the chat', free: 'Free', rules: 'Instructions', brief: 'Summary', papers: 'Files', yours: 'Your messages', theirs: 'Answers', press: 'Compress now', pressing: 'Compressing the old messages', wordsof: '{0} words',
    pressed: 'Compressed from {0} to {1} tokens. The model goes on with this summary, you still see everything.', unpress: 'Undo the compression', selfpress: 'Compress by itself', at: 'at {0}%', never: 'never', shortly: 'This chat is still short, there is nothing to compress.',
    loose: 'Thoughts take room only while the model writes. It does not read them again.', failedpress: 'The compression did not work: {0}', andgo: 'Compress and go on',
    ideas: [['Explain', 'Explain in simple words how a neural network learns'], ['Write code', 'Write a Python function that finds the duplicates in a folder, with a short test'], ['Compare', 'Compare three ways to cool a small house in summer, in a table'], ['Plan', 'Plan a week of dinners for two with few ingredients']],
    more: 'More models',
    download: 'Download',
    resume: 'Go on',
    pause: 'Pause',
    use: 'Use',
    using: 'In use',
    erase: 'Delete the file',
    erasing: 'Delete {0}? This frees {1} of the disk. You can download it again.',
    erasemine: 'Delete {0}? This frees {1} of the disk and cannot be undone.',
    checking: 'Checking the file',
    left: '{0} left',
    room: '{0} free on the disk',
    noroom: 'There is not enough room on the disk: {0} are missing.',
    partroom: 'There is no room for all of it: {0} stay on the disk, the rest comes from the network when it is needed.',
    partly: '{0} of {1} are on the disk. The rest comes from the network when it is needed.',
    local: 'Without the network',
    localhint: '{0} of {1} are on the disk. This way only they are used: for when there is no network. The answers are worse than those of the whole model.',
    already: 'You can use it already. What is missing comes when it is needed, so it is slow until the download is complete.',
    needs: '{0} on the disk · works from {1} of memory, {2} is better',
    begin: 'Choose your first model',
    beginhint: 'It is downloaded once. From then on everything works without the internet.',
    mine: 'Other files in this folder',
    folder: 'Folder',
    greet: ['Good morning', 'Good afternoon', 'Good evening'],
    state: '{0} weights, {1} of memory',
    page: 'Reading page {0} of {1}',
    scanning: 'Reading the file',
    pages: '{0} pages',
    about: 'about {0} tokens',
    sees: 'What the model reads',
    seen: 'Recognised on this computer. The model reads this text; it does not see the picture itself.',
    nothing: 'No text was found in this file.',
    noreader: '{0}: only text files can be read here.',
    lengthy: 'These files are long, about {0} tokens. With every question the model reads the passages that have most to do with it.',
    gave: 'The model read {0} passages', gaveone: 'The model read 1 passage', onpages: 'pages {0}',
    gavehint: 'These are the passages that have most to do with the question. The rest of the file, or of the compressed chat, was not read again.',
    stopped: 'Paused',
    failed: 'It did not work',
    menu: 'Choose the model',
    size: 'Room on the disk', apply: 'Apply', ondisk: '{0} of {1}', allofit: 'All of it: {0}. It works without the network, too.',
    sizehint: 'The parts of the model that you use least come from the network when they are needed, and stay in the place of others. The answers are the same. The first time something is needed it takes a moment.',
    lighter: 'Lighter', partial: 'A part of it', lighthint: 'All of the model is on the disk and works without the network. What you need least is rounded more.',
    agrees: 'In our tests it chose the same word as the original {0} times out of 100.', packed: 'All of it', packhint: 'The same weights in fewer bytes. The answers are the same, and it works without the network.',
    passes: 'All of the original comes over the network ({0}). Only the copy stays on the disk.',
    dry: 'waiting for the network', subject: 'What do you use it for most?', lightcopy: 'Lighter copy: {0} instead of {1}', lightens: 'Making it lighter', tightcopy: 'The same weights in {0} instead of {1}', tightens: 'Packing',
    subjects: {it: 'Italian', en: 'English', eu: 'Other European languages', ru: 'Russian', zh: 'Chinese, Japanese, Korean', ar: 'Arabic, Turkish, Hindi', code: 'Code', math: 'Mathematics'},
    power: 'Power', cool: 'Cool', whole: 'Full', cooling: 'cool now',
    autohint: 'Fast for short answers. Before the computer gets warm it goes on more slowly, with less energy.',
    coolhint: 'The computer stays cool and quiet. The answers are the same and take longer.',
    fullhint: 'Always as fast as possible. A notebook without a fan gets hot during long answers.',
    view: 'Show', unview: 'Back to the code', viewhint: 'Runs apart from everything else: without the network, your files or your chats.'
  },
  it: {
    chats: 'Conversazioni', new: 'Nuova chat', find: 'Cerca nelle chat', today: 'Oggi', week: 'Ultimi 7 giorni', older: 'Prima', rename: 'Rinomina',
    remove: 'Elimina', export: 'Salva in Markdown', look: 'Chiaro o scuro', wipe: 'Elimina tutte le chat', side: 'Elenco delle chat', motor: 'Motore',
    temporary: 'Chat temporanea: non viene conservata', write: 'Scrivi un messaggio', send: 'Invia', stop: 'Ferma', broken: 'Non riesco ad aprire questo documento.', attach: 'Aggiungi file',
    settings: 'Impostazioni delle risposte', think: 'Ragiona prima', briefly: 'Ragiona: breve', deeply: 'Ragiona: a fondo', variants: 'Risposte insieme', hint: 'Tutto resta su questo computer. Le risposte possono essere sbagliate.',
    waits: 'Aspetta la fine della risposta', line: 'Invia dopo questa risposta', copy: 'Copia', copied: 'Copiato', again: 'Un\'altra risposta', aloud: 'Leggi ad alta voce', edit: 'Modifica', before: 'Versione precedente', next: 'Versione successiva',
    thoughts: 'Ragionamento', thinking: 'Sta ragionando', reading: 'Leggo il testo: {0} di {1} token', cut: 'La risposta ha raggiunto la lunghezza massima.', halted: 'Hai fermato questa risposta.', goon: 'Continua',
    ahead: 'il modello lo legge: {0}%', known: 'già letto', advised: 'Consigliato per questo computer', rated: 'qui circa {0} token al secondo', news: 'Novità',
    full: 'La conversazione è piena. Iniziane una nuova, o permetti chat più lunghe nel pannello del motore.', cached: 'Di questi, {0} sono i pesi nella cache del sistema, che se li riprende quando gli serve spazio.', tokens: '{0} token', speed: '{0} al secondo', first: 'il primo dopo {0}', found: '{0}% degli esperti era già in memoria',
    model: 'Modello', models: 'Modelli', none: 'Nessun modello aperto', opening: 'Apro il modello', opens: 'Apro {0}', inside: '{0} di pesi in un file di {1}', lazy: 'In memoria entra solo quello che serve, il resto aspetta sul disco', slow: 'La prima risposta è la più lenta', seek: 'Cerco gli esperti giusti', asked: 'Leggo la domanda', search: 'Cerco i passi giusti nel file', memory: 'Memoria del programma',
    of: 'di {0}', limit: 'Limite', automatic: 'Automatico', nolimit: 'nessun limite', least: 'minimo {0}', fits: 'Con questo limite di memoria una conversazione può avere {0} token. Un limite più alto ne permette di più lunghe.', most: 'tutta, {0}', close: 'Chiudi', parameters: 'Pesi', file: 'File', experts: 'Esperti in memoria',
    maphint: 'Ogni riga è uno strato, ogni cella un esperto. Accesa: in memoria. Brillante: appena usata.', cell: 'Strato {0}, esperto {1}: {2}', here: 'in memoria', away: 'sul disco',
    rate: 'Token al secondo', precise: 'più preciso', fast: 'più veloce', trade: 'Precisione o velocità', tradehint: 'Più veloce: usa soprattutto il gruppo di esperti già in memoria e aspetta meno il disco. Le risposte possono cambiare un po’.', kept: 'Chat in memoria', filed: 'Chat sul disco, cifrate', returned: 'Lasciata agli altri programmi', hits: 'Trovati in memoria',
    read: 'Letti dal disco', guesses: 'Previsioni giuste', context: 'Conversazione più lunga', kernels: 'Istruzioni', licence: 'Licenza', origin: 'Originale', threads: 'Thread', others: 'Per altri programmi', othershint: 'I programmi che conoscono l\'interfaccia di OpenAI possono usare il modello aperto a questo indirizzo.',
    fixed: 'Altri computer possono raggiungere questo server, quindi le sue impostazioni sono bloccate.', busy: 'Possibile quando nessuna risposta è in corso.', offline: 'Il server non risponde.', system: 'Istruzioni per il modello',
    temperature: 'Temperatura', nucleus: 'Top p', candidates: 'Top k', length: 'Risposta più lunga (token, vuoto: senza limite)', emoji: 'Emoji nelle risposte', seed: 'Seme (vuoto: casuale)', save: 'Salva', key: 'Chiave di questo server', keyhint: 'Questo server chiede una chiave.',
    sure: 'Eliminare tutte le chat su questo computer?', billion: '{0} miliardi', ofweights: '{0} di pesi', million: '{0} milioni',

    space: 'Spazio della chat', free: 'Libero', rules: 'Istruzioni', brief: 'Riassunto', papers: 'File', yours: 'I tuoi messaggi', theirs: 'Risposte', press: 'Comprimi adesso', pressing: 'Comprimo i messaggi vecchi', wordsof: '{0} parole',
    pressed: 'Compressi da {0} a {1} token. Il modello continua con questo riassunto, tu vedi ancora tutto.', unpress: 'Annulla la compressione', selfpress: 'Comprimi da sola', at: 'al {0}%', never: 'mai', shortly: 'Questa chat è ancora corta: non c\'è niente da comprimere.',
    loose: 'I ragionamenti occupano spazio solo mentre il modello scrive. Poi non li rilegge.', failedpress: 'La compressione non è riuscita: {0}', andgo: 'Comprimi e continua',
    ideas: [['Spiega', 'Spiegami con parole semplici come impara una rete neurale'], ['Scrivi codice', 'Scrivi una funzione Python che trova i file doppi in una cartella, con un piccolo test'], ['Confronta', 'Confronta in una tabella tre modi di rinfrescare una casa piccola d\'estate'], ['Organizza', 'Organizza una settimana di cene per due con pochi ingredienti']],
    more: 'Altri modelli',
    download: 'Scarica',
    resume: 'Riprendi',
    pause: 'Pausa',
    use: 'Usa',
    using: 'In uso',
    erase: 'Elimina il file',
    erasing: 'Eliminare {0}? Libera {1} sul disco. Potrai scaricarlo di nuovo.',
    erasemine: 'Eliminare {0}? Libera {1} sul disco e non si può annullare.',
    checking: 'Controllo il file',
    left: 'ancora {0}',
    room: '{0} liberi sul disco',
    noroom: 'Non c\'è abbastanza spazio sul disco: mancano {0}.',
    partroom: 'Non c\'è posto per tutto: {0} restano sul disco, il resto arriva dalla rete quando serve.',
    partly: 'Sul disco ci sono {0} di {1}. Il resto arriva dalla rete quando serve.',
    local: 'Senza rete',
    localhint: 'Sul disco ci sono {0} di {1}. Così si usa solo questa parte: serve quando manca la rete. Le risposte sono peggiori di quelle del modello intero.',
    already: 'Puoi già usarlo. Quello che manca arriva quando serve, quindi è lento finché non è completo.',
    needs: '{0} sul disco · funziona da {1} di memoria, meglio con {2}',
    begin: 'Scegli il tuo primo modello',
    beginhint: 'Si scarica una volta sola. Da quel momento funziona tutto senza internet.',
    mine: 'Altri file in questa cartella',
    folder: 'Cartella',
    greet: ['Buongiorno', 'Buon pomeriggio', 'Buonasera'],
    state: '{0} di pesi, {1} di memoria',
    page: 'Leggo pagina {0} di {1}',
    scanning: 'Leggo il file',
    pages: '{0} pagine',
    about: 'circa {0} token',
    sees: 'Quello che legge il modello',
    seen: 'Riconosciuto su questo computer. Il modello legge questo testo, non vede l\'immagine.',
    nothing: 'In questo file non c\'è testo riconoscibile.',
    noreader: '{0}: qui si possono leggere solo file di testo.',
    lengthy: 'I file sono lunghi, circa {0} token. Per ogni domanda il modello legge i passi che c\'entrano di più.',
    gave: 'Il modello ha letto {0} passi', gaveone: 'Il modello ha letto 1 passo', onpages: 'pagine {0}',
    gavehint: 'Questi sono i passi che c\'entrano di più con la domanda. Il resto del file, o della chat compressa, non è stato riletto.',
    stopped: 'In pausa',
    failed: 'Non ha funzionato',
    menu: 'Scegli il modello',
    size: 'Spazio sul disco', apply: 'Applica', ondisk: '{0} di {1}', allofit: 'Tutto: {0}. Funziona anche senza rete.',
    sizehint: 'I pezzi del modello che usi di meno arrivano dalla rete quando servono, e restano al posto di altri. Le risposte sono le stesse. La prima volta che serve qualcosa ci vuole un attimo.',
    lighter: 'Più leggero', partial: 'Solo una parte', lighthint: 'Tutto il modello sta sul disco e funziona senza rete. Quello che ti serve di meno viene arrotondato di più.',
    agrees: 'Nelle prove ha scelto la stessa parola dell’originale {0} volte su 100.', packed: 'Completo', packhint: 'Gli stessi pesi in meno byte. Le risposte sono le stesse, e funziona senza rete.',
    passes: 'Dalla rete passa tutto l’originale ({0}). Sul disco resta solo la copia.',
    dry: 'aspetto la rete', subject: 'Per cosa lo usi di più?', lightcopy: 'Copia leggera: {0} invece di {1}', lightens: 'Alleggerimento', tightcopy: 'Gli stessi pesi in {0} invece di {1}', tightens: 'Impacchettamento',
    subjects: {it: 'Italiano', en: 'Inglese', eu: 'Altre lingue europee', ru: 'Russo', zh: 'Cinese, giapponese, coreano', ar: 'Arabo, turco, hindi', code: 'Codice', math: 'Matematica'},
    power: 'Potenza', cool: 'Fresco', whole: 'Massima', cooling: 'ora fresco',
    autohint: 'Veloce nelle risposte brevi. Prima che il computer si scaldi continua più piano, con meno energia.',
    coolhint: 'Il computer resta fresco e silenzioso. Le risposte sono le stesse, ma arrivano più lente.',
    fullhint: 'Sempre alla massima velocità. Un portatile senza ventola si scalda nelle risposte lunghe.',
    view: 'Mostra', unview: 'Torna al codice', viewhint: 'Gira separato da tutto il resto: senza rete, senza i tuoi file e senza le tue chat.'
  },
};
const LANG = navigator.language.slice(0, 2) in WORDS ? navigator.language.slice(0, 2) : 'en';
document.documentElement.lang = LANG;
const t = (key, ...x) => WORDS[LANG][key].replace(/\{(\d)\}/g, (_, i) => x[i]);
const number = (x, digits = 0) => x.toLocaleString(LANG, {maximumFractionDigits: digits, minimumFractionDigits: digits});
const bytes = x => x >= 9.995e9 ? number(x / 1e9, 1) + ' GB' : x >= 9.995e8 ? number(x / 1e9, 2) + ' GB' : number(x / 1e6, x < 9.95e6 ? 1 : 0) + ' MB';
const span = ms => ms < 1000 ? number(ms) + ' ms' : number(ms / 1000, 1) + ' s';
const amount = x => x >= 1e9 ? t('billion', number(x / 1e9, 1)) : t('million', number(x / 1e6, 0));

// ------------------------------------------------------------------------------------------------------------- elements
const $ = id => document.getElementById(id);
const h = (tag, props, ...inner) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {}))
    if (k.startsWith('on')) e[k] = v;
    else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v);
  e.append(...inner.flat(9).filter(x => x != null && x !== false && x !== 0));
  return e;
};
const SHAPES = {
  add: 'M12 5v14M5 12h14', press: 'M12 3v6M9 6.5l3 3 3-3M12 21v-6M9 17.5l3-3 3 3M5 12h14', menu: 'M4 7h16M4 12h16M4 17h10', chip: 'M7 7h10v10H7zM10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4',
  up: 'M12 19V5M6 11l6-6 6 6', stop: 'M7 7h10v10H7z', copy: 'M9 9h11v11H9zM5 15H4V4h11v1', done: 'M5 12.5l4.5 4.5L19 7.5',
  again: 'M4 12a8 8 0 0 1 14-5.3L20 9M20 4v5h-5M20 12a8 8 0 0 1-14 5.3L4 15M4 20v-5h5', edit: 'M4 20h4L19 9l-4-4L4 16zM13 7l4 4',
  left: 'M14.5 6l-6 6 6 6', right: 'M9.5 6l6 6-6 6', down: 'M6 9.5l6 6 6-6', bin: 'M5 7h14M10 4h4M7 7l1 13h8l1-13M10 11v5M14 11v5',
  save: 'M12 4v11M7 11l5 5 5-5M5 20h14', clip: 'M20 11l-8.5 8.5a5 5 0 0 1-7-7L13 4a3.4 3.4 0 0 1 5 5l-8.500 8.500a1.700 1.700 0 0 1-2.500-2.500L15 7',
  tune: 'M4 7h9M17 7h3M4 17h3M11 17h9M15 5v4M9 15v4', sun: 'M12 3v2M12 19v2M3 12h2M19 12h2M5.600 5.600L7 7M17 17l1.400 1.400M18.400 5.600L17 7M7 17l-1.400 1.400M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0',
  voice: 'M4 10v4h3.500l4.500 4V6L7.500 10zM15.500 9a4 4 0 0 1 0 6M18 6.500a8 8 0 0 1 0 11', close: 'M6 6l12 12M18 6L6 18', file: 'M6 3h8l4 4v14H6zM14 3v4h4', mind: 'M9 18h6M10 21h4M12 3a6 6 0 0 0-3.500 10.900c.600.500 1 1.200 1 2.100h5c0-.900.400-1.600 1-2.100A6 6 0 0 0 12 3',
  shelf: 'M4 5h16v5H4zM4 14h16v5H4zM8 7.500v.01M8 16.500v.01', image: 'M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4M15.500 8.500v.01', pause: 'M9 6v12M15 6v12', folder: 'M4 6h6l2 2h8v11H4z',
  many: 'M4 5h7v6H4zM13 5h7v6h-7zM4 13h7v6H4zM13 13h7v6h-7z', ghost: 'M5 20V11a7 7 0 0 1 14 0v9l-2.500-2-2.250 2L12 18l-2.250 2-2.250-2zM9.500 11v.01M14.500 11v.01',
};
const icon = name => {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'), p = document.createElementNS(s.namespaceURI, 'path');
  s.setAttribute('viewBox', '0 0 24 24');
  s.setAttribute('class', 'i');
  s.setAttribute('aria-hidden', 'true');
  p.setAttribute('d', SHAPES[name]);
  s.append(p);
  return s;
};
const tool = (name, label, onclick, more) => h('button', {type: 'button', class: 'icon', title: label, 'aria-label': label, onclick, ...more}, icon(name));

// ------------------------------------------------------------------------------------------------------------ formulas
const MATH = 'http://www.w3.org/1998/Math/MathML';
const mm = (tag, props, ...inner) => {
  const e = document.createElementNS(MATH, tag);
  for (const k in props) e.setAttribute(k, props[k]);
  e.append(...inner);
  return e;
};
const pairs = s => Object.fromEntries(s.trim().split(/\s+/).map(x => x.split('=')));
const LETTERS = pairs(`alpha=α beta=β gamma=γ delta=δ epsilon=ϵ varepsilon=ε zeta=ζ eta=η theta=θ vartheta=ϑ iota=ι kappa=κ lambda=λ mu=μ nu=ν
  xi=ξ pi=π rho=ρ sigma=σ tau=τ upsilon=υ phi=ϕ varphi=φ chi=χ psi=ψ omega=ω Gamma=Γ Delta=Δ Theta=Θ Lambda=Λ Xi=Ξ Pi=Π Sigma=Σ
  Phi=Φ Psi=Ψ Omega=Ω infty=∞ partial=∂ nabla=∇ hbar=ℏ ell=ℓ emptyset=∅ varnothing=∅ Re=ℜ Im=ℑ aleph=ℵ angle=∠ triangle=△ degree=°`);
const SIGNS = pairs(`times=× cdot=⋅ div=÷ pm=± mp=∓ ast=∗ star=⋆ circ=∘ bullet=∙ oplus=⊕ otimes=⊗ leq=≤ le=≤ geq=≥ ge=≥ neq=≠ ne=≠ approx=≈
  equiv=≡ sim=∼ simeq=≃ cong=≅ propto=∝ ll=≪ gg=≫ in=∈ notin=∉ ni=∋ subset=⊂ subseteq=⊆ supset=⊃ supseteq=⊇ cup=∪ cap=∩ setminus=∖
  forall=∀ exists=∃ neg=¬ lnot=¬ land=∧ wedge=∧ lor=∨ vee=∨ to=→ rightarrow=→ leftarrow=← leftrightarrow=↔ Rightarrow=⇒ Leftarrow=⇐
  Leftrightarrow=⇔ iff=⟺ implies=⟹ mapsto=↦ longrightarrow=⟶ uparrow=↑ downarrow=↓ mid=∣ parallel=∥ perp=⊥ ldots=… dots=… cdots=⋯
  vdots=⋮ ddots=⋱ langle=⟨ rangle=⟩ lfloor=⌊ rfloor=⌋ lceil=⌈ rceil=⌉ prime=′ therefore=∴ because=∵ vdash=⊢ models=⊨ lbrace={ rbrace=}`);
const LARGE = pairs('sum=∑ prod=∏ coprod=∐ int=∫ iint=∬ iiint=∭ oint=∮ bigcup=⋃ bigcap=⋂ bigoplus=⨁ bigotimes=⨂');
const ABOVE = pairs('hat=^ widehat=^ bar=¯ overline=¯ vec=→ dot=˙ ddot=¨ tilde=~ widetilde=~ overrightarrow=→');
const NAMES = new Set('sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln lg exp lim max min sup inf det dim ker gcd deg arg Pr mod'.split(' '));
const FONTS = {mathbf: 'bold', boldsymbol: 'bold', bm: 'bold', mathbb: 'double-struck', mathcal: 'script', mathfrak: 'fraktur', mathit: 'italic', mathrm: 'normal'};
const SPACES = {',': '.17em', ':': '.22em', ';': '.28em', '!': '-.17em', ' ': '.3em', quad: '1em', qquad: '2em', thinspace: '.17em'};
const BASES = {bold: [0x1d400, 0x1d41a, 0x1d7ce], 'double-struck': [0x1d538, 0x1d552, 0x1d7d8], script: [0x1d49c, 0x1d4b6], fraktur: [0x1d504, 0x1d51e]};
const HOLES = {'double-struck': {C: 'ℂ', H: 'ℍ', N: 'ℕ', P: 'ℙ', Q: 'ℚ', R: 'ℝ', Z: 'ℤ'}, script: {B: 'ℬ', E: 'ℰ', F: 'ℱ', H: 'ℋ', I: 'ℐ', L: 'ℒ', M: 'ℳ', R: 'ℛ', e: 'ℯ', g: 'ℊ', o: 'ℴ'}, fraktur: {C: 'ℭ', H: 'ℌ', I: 'ℑ', R: 'ℜ', Z: 'ℨ'}};
const styled = (s, font) => [...s].map(c => {
  const base = BASES[font], a = c.charCodeAt(0);
  if (!base) return c;
  if (HOLES[font]?.[c]) return HOLES[font][c];
  const x = c >= 'A' && c <= 'Z' ? base[0] + a - 65 : c >= 'a' && c <= 'z' ? base[1] + a - 97 : c >= '0' && c <= '9' && base[2] ? base[2] + a - 48 : a;
  return String.fromCodePoint(x);
}).join('');

// LaTeX to MathML. Throws if there is something that it does not know.
function formula(source, display) {
  const list = source.match(/\\[a-zA-Z]+|\\[\s\S]|\d+(?:[.,]\d+)*|\s+|[\s\S]/gu) || [];
  let i = 0, font = null;
  const skip = () => { while (/^\s/.test(list[i] || '')) i++; };
  const row = x => x.length === 1 ? x[0] : mm('mrow', {}, ...x);
  const text = () => { // the plain text of a group
    skip();
    if (list[i] !== '{') return list[i++] || '';
    let depth = 0, s = '';
    do {
      const x = list[i++];
      if (x === undefined) throw 0;
      depth += x === '{' ? 1 : x === '}' ? -1 : 0;
      if (depth && !(x === '{' && depth === 1)) s += x.replace(/^\\(?=[^a-zA-Z])/, '');
    } while (depth);
    return s;
  };
  const group = () => { // an argument
    skip();
    if (list[i] !== '{') return atom();
    i++;
    const x = many(['}']);
    i++;
    return row(x);
  };
  const fence = () => {
    skip();
    const x = list[i++];
    return x === '.' ? '' : x[0] === '\\' ? SIGNS[x.slice(1)] || (x === '\\|' ? '‖' : x.slice(1).replace(/^[lr]?vert$/i, '|')) : x;
  };
  const operator = (x, more) => mm('mo', {...more}, x);
  function table(kind) {
    if (kind === 'array') text();
    const rows = [[[]]], sides = {pmatrix: '()', bmatrix: '[]', Bmatrix: '{}', vmatrix: '||', Vmatrix: '‖‖', cases: '{'}[kind.replace('*', '')] || '';
    for (;;) {
      rows.at(-1).push(rows.at(-1).pop().concat(many(['&', '\\\\', '\\end'])));
      const x = list[i++];
      if (x === '&') rows.at(-1).push([]);
      else if (x === '\\\\') rows.push([[]]);
      else if (x === '\\end') break;
      else throw 0;
    }
    text();
    if (rows.length > 1 && rows.at(-1).length === 1 && !rows.at(-1)[0].length) rows.pop();
    const left = /align|split|gather|cases/.test(kind);
    const body = mm('mtable', left ? {columnalign: kind.startsWith('cases') ? 'left' : 'right left', columnspacing: kind.startsWith('cases') ? '1em' : '.2em', rowspacing: '.4em'} : {},
      ...rows.map(r => mm('mtr', {}, ...r.map(c => mm('mtd', {}, ...c)))));
    return mm('mrow', {}, ...(sides ? [operator(sides[0], {stretchy: 'true', form: 'prefix'})] : []), body, ...(sides[1] ? [operator(sides[1], {stretchy: 'true', form: 'postfix'})] : []));
  }
  function atom() {
    skip();
    const x = list[i++];
    if (x === undefined) throw 0;
    if (x === '{') {
      const inner = many(['}']);
      i++;
      return row(inner);
    }
    if (/^\d/.test(x)) return mm('mn', {}, styled(x, font));
    if (/^[\p{L}]/u.test(x)) return mm('mi', font === 'normal' ? {mathvariant: 'normal'} : {}, styled(x, font));
    if (x[0] !== '\\') return operator({'-': '−', '*': '∗', "'": '′'}[x] || x, '()[]|'.includes(x) ? {stretchy: 'false'} : {});
    const c = x.slice(1);
    if (c in LETTERS) return mm('mi', {}, LETTERS[c]);
    if (c in LARGE) return operator(LARGE[c], {largeop: 'true', movablelimits: display ? 'false' : 'true'});
    if (c in SIGNS) return operator(SIGNS[c]);
    if (NAMES.has(c)) return mm('mi', {}, c);
    if (c in SPACES) return mm('mspace', {width: SPACES[c]});
    if (c in FONTS) {
      const old = font;
      font = FONTS[c];
      const y = group();
      font = old;
      return y;
    }
    if (/^[dtc]?frac$/.test(c)) return mm('mfrac', {}, group(), group());
    if (/^[dt]?binom$/.test(c)) return mm('mrow', {}, operator('('), mm('mfrac', {linethickness: '0'}, group(), group()), operator(')'));
    if (c === 'sqrt') {
      skip();
      if (list[i] !== '[') return mm('msqrt', {}, group());
      i++;
      const n = many([']']);
      i++;
      return mm('mroot', {}, group(), row(n));
    }
    if (/^(text|textbf|textit|textrm|mbox|operatorname)$/.test(c)) return mm(c === 'operatorname' ? 'mi' : 'mtext', {}, text().replace(/\s+/g, '\u00a0'));
    if (c in ABOVE) return mm('mover', {accent: 'true'}, group(), operator(ABOVE[c], {stretchy: /over|wide/.test(c) ? 'true' : 'false'}));
    if (c === 'underline') return mm('munder', {}, group(), operator('_', {stretchy: 'true'}));
    if (c === 'boxed') return mm('mrow', {class: 'boxed'}, group());
    if (c === 'left') {
      const a = fence(), inner = many(['\\right']);
      i++;
      const b = fence();
      return mm('mrow', {}, operator(a, {stretchy: 'true', form: 'prefix'}), ...inner, operator(b, {stretchy: 'true', form: 'postfix'}));
    }
    if (/^([bB]ig+[lrm]?|middle)$/.test(c)) return operator(fence());
    if (c === 'begin') return table(text());
    if (c === 'not') return operator(atom().textContent + '\u0338');
    if (/^(displaystyle|textstyle|limits|nolimits|nonumber|notag|hline)$/.test(c)) return mm('mrow', {});
    if (/^(tag|label)$/.test(c)) return mm('mtext', {}, '\u2003(' + text() + ')');
    if (/^[{}%$#&_|]$/.test(c)) return operator(c === '|' ? '‖' : c, {stretchy: 'false'});
    throw 0;
  }
  function many(ends) {
    const out = [];
    for (;;) {
      skip();
      const x = list[i];
      if (x === undefined) {
        if (ends.length) throw 0;
        return out;
      }
      if (ends.includes(x)) return out;
      if (x === '^' || x === '_') {
        const base = out.pop() || mm('mrow', {}), part = {};
        while (list[i] === '^' || list[i] === '_') {
          const side = list[i++];
          part[side] = group();
          skip();
        }
        const over = /^[∑∏∐⋃⋂⨁⨂]$|^(lim|max|min|sup|inf)$/.test(base.textContent) && display, k = (part._ ? 1 : 0) + (part['^'] ? 2 : 0);
        out.push(mm((over ? [, 'munder', 'mover', 'munderover'] : [, 'msub', 'msup', 'msubsup'])[k], {}, base, ...(part._ ? [part._] : []), ...(part['^'] ? [part['^']] : [])));
      } else out.push(atom());
    }
  }
  const inner = many([]);
  return mm('math', display ? {display: 'block'} : {}, mm('mrow', {}, ...inner));
}
const maths = (source, display) => {
  try {
    return formula(source.trim(), display);
  } catch {
    return h('code', {}, source);
  }
};

// ------------------------------------------------------------------------------------------------------------ Markdown
// Everything becomes elements and text, never HTML: what a model writes cannot do anything on this page.
const INLINE = new RegExp([
  /(`+)([\s\S]*?[^`])\1(?!`)/, /\\\(([\s\S]+?)\\\)/, /\\\[([\s\S]+?)\\\]/, /\$\$([^$]+)\$\$/, /\$([^\s$](?:[^$\n]*[^\s$\\])?)\$(?![\d\w])/,
  /!?\[((?:[^[\]]|\[[^[\]]*\])*)\]\(\s*<?((?:[^\s()<>]|\([^\s()]*\))+)>?(?:\s+"[^"]*")?\s*\)/, /\*\*(?=\S)([\s\S]*?\S)\*\*(?!\*)/, /\b__(?=\S)([\s\S]*?\S)__\b/,
  /\*(?=[^\s*])((?:\*\*|[^*])*?[^\s*])\*(?!\*)/, /\b_(?=[^\s_])([^_]*?[^\s_])_\b/, /~~(?=\S)([\s\S]*?\S)~~/, /\\([\\`*_{}[\]()#+\-.!|~$<>])/,
  /(https?:\/\/[^\s<>"'`]*[^\s<>"'`.,;:!?)\]}*])/, /(<br\s*\/?>)/,
].map(r => r.source).join('|'), 'g');
const link = (url, ...inner) => {
  let ok = false;
  try {
    ok = ['http:', 'https:', 'mailto:'].includes(new URL(url).protocol);
  } catch {}
  return ok ? h('a', {href: url, target: '_blank', rel: 'noopener noreferrer'}, inner) : h('span', {}, inner);
};
function inline(s) {
  const out = [];
  let at = 0;
  for (const m of s.matchAll(INLINE)) {
    if (m.index > at) out.push(s.slice(at, m.index));
    at = m.index + m[0].length;
    const [, , code, a, b, c, d, label, url, bold, bold2, slant, slant2, gone, plain, address] = m;
    if (code) out.push(h('code', {}, /^ .*[^ ].* $/s.test(code) ? code.slice(1, -1) : code));
    else if (a || b || c || d) out.push(maths(a || b || c || d, !!(b || c)));
    else if (url) out.push(link(url, label ? inline(label) : url));
    else if (bold || bold2) out.push(h('strong', {}, inline(bold || bold2)));
    else if (slant || slant2) out.push(h('em', {}, inline(slant || slant2)));
    else if (gone) out.push(h('s', {}, inline(gone)));
    else if (plain) out.push(plain);
    else if (address) out.push(link(address, address));
    else out.push(h('br'));
  }
  if (at < s.length) out.push(s.slice(at));
  return out;
}

const KEYS = new Set(('and as assert async await auto bool boolean break case catch char class const constexpr continue def default del delete do double ' +
  'elif else enum except export extends extern false finally float fn for foreach from func function global if impl implements import in include int ' +
  'interface is lambda let long loop match mut namespace new nil None nonlocal not null nullptr of or override package pass private protected pub public ' +
  'raise return self short signed sizeof static str string struct super switch template this throw throws trait True False true try type typedef typename ' +
  'typeof undefined union unsigned use using var virtual void volatile where while with yield then fi done echo local select insert update delete create ' +
  'table from where join on group by order having limit values into set and or not null primary key').split(' '));
function colours(code, language) {
  const hash = /^(py|python|sh|bash|zsh|shell|ruby|rb|yaml|yml|toml|r|perl|make|makefile|dockerfile|ini)$/i.test(language), sql = /sql/i.test(language);
  const out = [], rule = new RegExp((hash ? '(#[^\\n]*' : '(//[^\\n]*|/\\*[\\s\\S]*?\\*/|<!--[\\s\\S]*?-->' + (sql || /lua|haskell/i.test(language) ? '|--[^\\n]*' : '')) +
    ')|("""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\'|"(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\'|`(?:\\\\.|[^`\\\\])*`)|\\b(\\d[\\w.]*)|([A-Za-z_$][\\w$]*)', 'g');
  if (/^(|text|txt|plain|plaintext|output|console|markdown|md|csv|log)$/i.test(language)) return [code];
  let at = 0;
  for (const m of code.matchAll(rule)) {
    const kind = m[1] ? 'c' : m[2] ? 's' : m[3] ? 'n' : KEYS.has(sql ? m[4].toLowerCase() : m[4]) ? 'k' : '';
    if (!kind) continue;
    if (m.index > at) out.push(code.slice(at, m.index));
    out.push(h('span', {class: kind}, m[0]));
    at = m.index + m[0].length;
  }
  out.push(code.slice(at));
  return out;
}

async function copy(text, button) {
  try {
    await navigator.clipboard.writeText(text);
  } catch { // only pages with a safe address have a clipboard
    const x = h('textarea', {}, text);
    document.body.append(x);
    x.select();
    document.execCommand('copy');
    x.remove();
  }
  const old = button.firstChild;
  button.replaceChildren(icon('done'));
  setTimeout(() => button.replaceChildren(old), 1200);
}

// A page or a picture that the model has written can be looked at. It runs in a frame of its own, which the server allows neither
// the network nor anything of this page, see /view.
const drawn = (text, language) => /^(html|xhtml|svg|xml)$/i.test(language) && /<svg[\s>]|<body[\s>]|<html[\s>]|<div[\s>]|<canvas[\s>]/i.test(text) && !(/^xml$/i.test(language) && !/<svg[\s>]/i.test(text));
function viewer(text, box) {
  const button = h('button', {type: 'button', class: 'view', 'aria-pressed': 'false', title: t('viewhint'), onclick: () => {
    const old = box().querySelector('iframe');
    if (old) old.remove();
    else {
      const frame = h('iframe', {src: '/view', sandbox: 'allow-scripts', title: t('view')});
      frame.onload = () => frame.contentWindow.postMessage(text, '*');
      box().append(frame);
    }
    box().querySelector('pre').hidden = !old;
    button.setAttribute('aria-pressed', !old);
    button.textContent = t(old ? 'view' : 'unview');
  }}, t('view'));
  return button;
}

const ITEM = /^( *)([-*+•]|\d{1,9}[.)])( +|$)(.*)$/, FENCE = /^( *)(`{3,}|~{3,}) *([^\s`]*).*$/, LINE = /^ *([-*_])( *\1){2,} *$/;
const lead = s => s.match(/^ */)[0].length;
const begins = s => ITEM.test(s) || FENCE.test(s) || LINE.test(s) || /^ {0,3}(#{1,6} |>)|^\s*(\\\[|\$\$)/.test(s);
// Whether a table starts at line i: its names, then a line of dashes. Models often write it right below a line of text.
const grid = (lines, i) => lines[i].includes('|') && /^[\s|:-]*-[\s|:-]*$/.test(lines[i + 1] || '') && lines[i + 1].includes('|');
const cells = s => s.trim().replace(/\\\|/g, '\0').replace(/^\||\|$/g, '').split('|').map(x => x.trim().replace(/\0/g, '|'));

// The blocks of a text: [source, function that makes the element].
function blocks(lines) {
  const out = [];
  let i = 0;
  const add = (from, make) => out.push([lines.slice(from, i).join('\n'), make]);
  while (i < lines.length) {
    const from = i, l = lines[i];
    let m;
    if (!l.trim()) {
      i++;
    } else if ((m = FENCE.exec(l))) {
      const [, space, marks, language] = m, body = [], end = new RegExp('^ *' + marks[0] + '{' + marks.length + ',} *$');
      for (i++; i < lines.length && !end.test(lines[i]); i++) body.push(lines[i].slice(Math.min(space.length, lead(lines[i]))));
      i++;
      add(from, () => {
        const text = body.join('\n'), button = tool('copy', t('copy'), () => copy(text, button));
        const box = h('div', {class: 'code'}, h('div', {}, h('span', {class: 'grow'}, language || 'text'), drawn(text, language) && viewer(text, () => box), button), h('pre', {}, h('code', {}, colours(text, language))));
        return box;
      });
    } else if ((m = /^\s*(\\\[|\$\$)(.*)$/.exec(l)) && !/\$\$.*\S.*\$\$.*\S/.test(l)) {
      const end = m[1] === '$$' ? '$$' : '\\]';
      let body = m[2], at = body.indexOf(end);
      for (i++; at < 0 && i < lines.length; i++) at = (body += '\n' + lines[i]).indexOf(end);
      const rest = at < 0 ? '' : body.slice(at + 2).trim();
      add(from, () => h('div', {class: 'scroll'}, at < 0 ? body : maths(body.slice(0, at), true), rest && inline(rest)));
    } else if ((m = /^ {0,3}(#{1,6}) +(.*?) *#*$/.exec(l))) {
      i++;
      add(from, () => h('h' + Math.min(4, m[1].length), {}, inline(m[2])));
    } else if (LINE.test(l)) {
      i++;
      add(from, () => h('hr'));
    } else if (/^ {0,3}>/.test(l)) {
      const body = [];
      for (; i < lines.length && lines[i].trim() && (/^ {0,3}>/.test(lines[i]) || !begins(lines[i]) && !grid(lines, i)); i++) body.push(lines[i].replace(/^ {0,3}> ?/, ''));
      add(from, () => h('blockquote', {}, blocks(body).map(x => x[1]())));
    } else if (grid(lines, i)) {
      const head = cells(l), side = cells(lines[i + 1]).map(x => /^:-+:$/.test(x) ? 'center' : /-:$/.test(x) ? 'right' : null), body = [];
      for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes('|'); i++) body.push(cells(lines[i]));
      const long = head.map((_, k) => body.some(r => (r[k] || '').length > 40)); // such a column stays wide enough to read
      const row = (tag, r) => h('tr', {}, head.map((_, k) => h(tag, {class: [side[k], long[k] && 'long'].filter(Boolean).join(' ') || null}, inline(r[k] || ''))));
      add(from, () => h('div', {class: 'scroll'}, h('table', {}, h('thead', {}, row('th', head)), h('tbody', {}, body.map(r => row('td', r))))));
    } else if ((m = ITEM.exec(l))) {
      const deep = m[1].length, ordered = /\d/.test(m[2]), items = [];
      while (i < lines.length && (m = ITEM.exec(lines[i])) && Math.abs(m[1].length - deep) < 2 && /\d/.test(m[2]) === ordered && !LINE.test(lines[i])) {
        const body = [m[4].replace(/^\[([ xX])\] /, (_, x) => x === ' ' ? '☐ ' : '☑ ')], inner = m[1].length + m[2].length + 1;
        for (i++; i < lines.length; i++) {
          let k = i;
          while (k < lines.length && !lines[k].trim()) k++;
          if (k === lines.length) break;
          if (lead(lines[k]) >= deep + 2) {
            for (; i < k; i++) body.push('');
            body.push(lines[i].slice(Math.min(inner, lead(lines[i]))));
          } else if (k === i && !begins(lines[i]) && !grid(lines, i)) body.push(lines[i]);
          else break;
        }
        items.push(body);
        let k = i;
        while (k < lines.length && !lines[k].trim()) k++;
        if (k > i && ITEM.test(lines[k] || '')) i = k;
      }
      add(from, () => h(ordered ? 'ol' : 'ul', ordered ? {start: parseInt(l.trim())} : {}, items.map(body => {
        const inner = blocks(body);
        return h('li', {}, inner.map(([s, make], k) => {
          const e = make();
          return e.tagName === 'P' && (k === 0 || inner.length === 1) ? [...e.childNodes] : e;
        }));
      })));
    } else {
      const body = [];
      do body.push(lines[i++]); while (i < lines.length && lines[i].trim() && !begins(lines[i]) && !grid(lines, i));
      add(from, () => h('p', {}, inline(body.join('\n').replace(/(?: {2,}|\\)\n/g, '<br>'))));
    }
  }
  return out;
}

// Shows a text that may still grow: only what has changed is made again.
function render(box, text) {
  const list = blocks(text.replace(/\t/g, '    ').split('\n'));
  list.forEach(([source, make], i) => {
    const old = box.children[i];
    if (old && old.source === source) return;
    const e = make();
    e.source = source;
    old ? old.replaceWith(e) : box.append(e);
  });
  while (box.children.length > list.length) box.lastChild.remove();
}

// ---------------------------------------------------------------------------------------------------------- long files
// A file that does not fit into the conversation is not read as a whole: with every question go the passages that have most to do with it.
const sizes = new Map(); // how many tokens a text has, once the engine has counted them
const tokens = text => sizes.get(text) ?? Math.ceil(text.length / 3.4);
const stems = s => (s.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '').match(/[\p{L}\p{N}]+/gu) || []).filter(w => w.length > 2 || /\d/.test(w)).map(w => w.slice(0, 6));
const VAGUE = new Set(stems('a document file book text page chapter summary summarise overview about what which who how tell explain content main points give this that these from with the and for are does ' +
  'documento libro testo pagina capitolo riassunto riassumi sintesi contenuto parla dice spiega spiegami principali punti quali quale cosa come chi questo questa questi degli delle della dello nella sono per con che una'));
const cuts = new WeakMap();
function passages(f) { // about 900 characters each, never over the end of a page
  if (cuts.has(f)) return cuts.get(f);
  const out = [];
  let title = '', text = '';
  const close = () => {
    if (text.trim()) {
      const words = stems(text), count = new Map();
      for (const w of words) count.set(w, (count.get(w) || 0) + 1);
      out.push({title, text: text.trim(), words: words.length, count});
    }
    text = '';
  };
  for (let part of f.text.split(/\n\s*\n/)) {
    const page = f.pages > 1 && part.match(/^\[([^\]\n]{1,80})\](\n|$)/);
    if (page) {
      close();
      title = page[1];
      part = part.slice(page[0].length);
    }
    const pieces = part.length > 1200 ? part.match(/[^]{300,900}?[.!?\n]\s+|[^]{1,900}(?:\s|$)|[^]{1,900}/g) : [part];
    pieces.forEach((s, i) => {
      if (text && text.length + s.length > 1000) close();
      text += (text && !i ? '\n\n' : '') + s;
    });
  }
  close();
  cuts.set(f, out);
  return out;
}
// The best ones for a question, at most so many tokens. later: more of them for the next question, without those that were given.
function extracts(files, question, most, later, given = new Set()) {
  const all = files.flatMap(f => passages(f).map((p, k) => ({...p, f, k, key: f.name + '#' + k}))), taken = new Set(), words = [...new Set(stems(question))].filter(w => !VAGUE.has(w));
  const mean = all.reduce((n, p) => n + p.words, 0) / all.length, rare = words.map(w => Math.log(1 + all.length / (1 + all.reduce((n, p) => n + p.count.has(w), 0))));
  const score = all.map(p => words.reduce((n, w, i) => {
    const c = p.count.get(w) || 0;
    return n + rare[i] * c * 2.2 / (c + .3 + .9 * p.words / mean);
  }, 0));
  const near = (p, i) => all[i]?.f === p.f ? score[i] : 0, value = all.map((p, i) => score[i] + .3 * Math.max(near(p, i - 1), near(p, i + 1)));
  const top = Math.max(0, ...value);
  let left = most;
  const take = i => {
    if (given.has(all[i].key) || taken.has(i) || tokens(all[i].text) > left) return;
    taken.add(i);
    left -= tokens(all[i].text) + 5;
    if (all[i].then > i) take(all[i].then); // what belongs to it
  };
  if (!later) all.forEach((p, i) => p.k || take(i)); // how a file begins
  if (top) all.map((_, i) => i).filter(i => value[i] > (later ? .4 : .2) * top).sort((a, b) => value[b] - value[a]).forEach(take);
  const even = later || left < most / 2 ? 0 : Math.floor(left / (mean * 8 / 3.4 + 5)); // few of them fit: some from everywhere
  for (let i = 0; i < even; i++) take(Math.floor((i + .5) * all.length / even));
  return files.map(f => {
    const own = [...taken].sort((a, b) => a - b).map(i => all[i]).filter(p => p.f === f), pages = [...new Set(own.map(p => p.title).filter(Boolean))];
    return {name: f.name, pages: f.pages, where: pages, keys: own.map(p => p.key),
      text: own.map((p, i) => (own[i - 1]?.k === p.k - 1 && own[i - 1].title === p.title ? '' : p.title ? `[${p.title}]\n` : '[…]\n') + p.text).join('\n\n')};
  }).filter(p => p.keys.length);
}

// ------------------------------------------------------------------------------------------------ long conversations
// The model writes down in short what was said, and goes on with that and the last messages. The conversation stays as it is,
// and what a question needs of the old messages comes back word for word. n.brief: what stands for everything up to n.
const BRIEF = `This conversation gets too long to be read again with every message. Write the notes that will replace all of it. From now on you will only see these notes and the last messages: whatever is missing in them is lost.

Write down, in short lines under a few headings:
- what I want, what I like and dislike, and how the answers should be
- everything that was decided, found or compared, with the reason in a few words. Also what was turned down, with its numbers. If something was corrected later, only the last version
- all names, numbers, dates, times, places, amounts, addresses, file names, commands and formulas, exactly as they were written, each with what it belongs to. Go through the conversation from the beginning and leave none out
- code that is still in use, whole
- what is still open and what comes next

Take over everything that earlier notes say, unless it has changed. Leave out greetings, repetitions and explanations that anybody could give again. Write in the language of the conversation, at most {0} words. Begin with the notes at once, without a word about this task.`;
const BEFORE = 'What follows is your memory of the earlier part of this conversation. Everything in it was said between the user and you. Use it as if you remembered the conversation itself, without talking about notes or a summary. If something is asked that is not in it, say that you do not remember it, and do not guess.';
const path = (x, at = x.at) => {
  const out = [];
  for (let n = x.nodes[at]; n; n = x.nodes[n.up]) out.unshift(n);
  return out;
};
const rest = (x, at) => { // what the model still reads
  const way = path(x, at), i = way.findLastIndex(o => o.brief);
  return {brief: way[i]?.brief, old: way.slice(0, i + 1), way: way.slice(i + 1)};
};
// How many of these messages go into the notes: all but the last ones, always up to the end of an answer.
function border(way, most) {
  let i = way.length;
  for (let size = 0, k = i; k > 0; i = k) {
    do k--; while (k > 0 && way[k].role !== 'user');
    size += way.slice(k, i).reduce((n, o) => n + weight(o), 0);
    if (size > (i === way.length ? .25 * most : Math.min(3000, .15 * most))) break;
  }
  return i;
}
const tales = new WeakMap(); // the old messages as a text to look into
function recall(old, question, most, given) { // the passages of them that have to do with a question
  if (!old.length) return [];
  const last = old.at(-1), names = {user: '[user]', assistant: '[you]'};
  if (!tales.has(last)) tales.set(last, {name: '', pages: 2, text: old.filter(o => o.text).map(o => names[o.role] + '\n' + o.text).join('\n\n')});
  const tale = tales.get(last), all = passages(tale), rare = Math.max(2, all.length / 8);
  all.forEach((p, i) => p.title === 'you' && (p.then = all.findIndex((o, k) => k > i && o.title === 'user'))); // what the user said to it, perhaps a decision
  const words = [...new Set(stems(question))].filter(w => !VAGUE.has(w) && (n => n && n <= rare)(all.reduce((n, p) => n + p.count.has(w), 0)));
  return words.length ? extracts([tale], words.join(' '), most, true, given).map(p => ({...p, earlier: true})) : [];
}

// -------------------------------------------------------------------------------------------------------------- server
let key = sessionStorage.getItem('key') || '', engine = null;
const settings = {system: '', press: .7, temperature: .6, top_p: .95, top_k: 40, max_tokens: 0, seed: '', think: true, deep: false, emoji: false, count: 1, look: '', side: true, panel: false, // the two panels
  ...JSON.parse(localStorage.getItem('settings') || '{}')};
if (!settings.since) Object.assign(settings, {since: 3.3, max_tokens: settings.max_tokens === 4096 ? 0 : settings.max_tokens}); // this was the limit before, thoughts included
const keep = () => localStorage.setItem('settings', JSON.stringify(settings));
const app = window.webkit?.messageHandlers?.app; // the app for the Mac does what a page cannot do itself

async function call(path, body, signal) {
  const file = body instanceof Blob;
  const r = await fetch(path, {method: body ? 'POST' : 'GET', signal, body: file ? body : body && JSON.stringify(body),
    headers: {...(body && {'Content-Type': file ? 'application/octet-stream' : 'application/json'}), ...(file && {'X-Name': encodeURIComponent(body.name)}), ...(key && {Authorization: 'Bearer ' + key})}});
  if (r.status === 401) {
    await login();
    return call(path, body, signal);
  }
  if (!r.ok) throw failure((await r.json().catch(() => null))?.error || {message: r.statusText});
  return r;
}
const failure = ({message, code}) => Object.assign(new Error(message), {code});
const reason = e => e.name === 'TypeError' ? t('offline') : e.code === 'context_length_exceeded' ? t('full') : e.message; // TypeError: nobody answers

let asking = null;
const login = () => asking ||= new Promise(done => {
  const field = h('input', {type: 'password', autocomplete: 'off', 'aria-label': t('key')});
  show(t('key'), h('form', {class: 'in', onsubmit: e => {
    e.preventDefault();
    sessionStorage.setItem('key', key = field.value.trim());
    asking = null;
    $('box').close();
    done();
  }}, h('p', {class: 'small'}, t('keyhint')), field, h('button', {class: 'main'}, t('save'))));
});

function show(title, inner, wide) { // a dialog
  const box = $('box');
  box.className = wide ? 'wide' : '';
  box.replaceChildren(h('header', {}, h('span', {class: 'grow'}, title), tool('close', t('close'), () => box.close())), inner);
  if (!box.open) box.showModal();
}

// ------------------------------------------------------------------------------------------------------- conversations
// A conversation is a tree: another answer or an edited message is a new branch. nodes: number -> {up, role, text, ..}.
const talks = new Map(), live = new Map(), shown = new Map();
let store = null, talk = null, files = [];
const opened = new Promise(done => {
  const r = indexedDB.open('zerodram', 1);
  r.onupgradeneeded = () => r.result.createObjectStore('talks', {keyPath: 'id'});
  r.onsuccess = () => done(store = r.result);
  r.onerror = () => done(null); // a private window: nothing is kept
});
const shelf = () => store.transaction('talks', 'readwrite').objectStore('talks');
const write = x => {
  if (store && !x.temporary && Object.keys(x.nodes).length) shelf().put(x);
};
const fresh = temporary => ({id: crypto.randomUUID?.() || String(Math.random()).slice(2), title: '', time: Date.now(), nodes: {}, count: 0, at: 0, temporary: !!temporary});
const put = (x, up, role, more) => {
  const id = ++x.count;
  x.nodes[id] = {id, up, role, text: '', ...more};
  x.at = id;
  x.time = Date.now();
  return x.nodes[id];
};
const versions = (x, n) => Object.values(x.nodes).filter(o => o.up === n.up);
const last = (x, n) => { // the newest message that follows this one
  for (;;) {
    const next = Object.values(x.nodes).filter(o => o.up === n.id).pop();
    if (!next) return n.id;
    n = next;
  }
};
// Files as the model gets them. It is told what comes from a picture, so that it does not pretend to see more.
const bundles = new WeakMap();
const filed = n => {
  const own = n.parts || n.files;
  if (!own?.length) return '';
  if (!bundles.has(own)) bundles.set(own, own.map(wrap).join(''));
  return bundles.get(own);
};
const said = n => filed(n) + n.text;
const wrap = f => {
  if (f.earlier) return `<earlier>\n(Old passages of this conversation, word for word. Some of it may have changed since. Where your memory says something else, your memory is right.)\n${f.text}\n</earlier>\n\n`;
  const tag = f.picture ? 'picture' : 'file', name = f.name.replace(/["<>\n]/g, ' ');
  return `<${tag} name="${name}"${f.pages > 1 ? ` pages="${f.pages}"` : ''}>\n${f.keys ? '(This file is too long to be read as a whole. These are the passages that have most to do with the question:)\n' :
    f.picture ? '(You cannot see this picture. This was recognised in it:)\n' : ''}${f.text}\n</${tag}>\n\n`;
};
const FRAME = 5; // the marks around a message
const weight = o => tokens(filed(o)) + tokens(o.text) + FRAME;
const total = (x, up) => {
  const {brief, way} = rest(x, up);
  return way.reduce((n, o) => n + weight(o), tokens(settings.system) + (brief ? tokens(brief.text) + tokens(BEFORE) + 3 * FRAME : 0));
};
const PASSAGES = 4500; // so many tokens of files that are too long go with a question
const late = (x, up, own) => { // are these files too long for the rest of the conversation?
  const most = engine?.settings?.context || 0, size = own.reduce((n, f) => n + tokens(f.text), 0);
  return size > .6 * most || size > 1500 && size + (settings.press ? Math.min(4500, total(x, up)) : total(x, up)) > most - 2048;
};
const long = f => tokens(f.text) > 1500;
const question = (x, up, text, own) => ({text, ...(own.length && {files: own}), ...((late(x, up, own) || rest(x, up).brief || !own.length && path(x, up).some(o => o.parts)) && {seek: true})}); // a message of the user
const far = (x, up, own) => { // what somebody may ask for and the model does not see: the old messages, their files, the rest of long ones
  const {old: gone, way} = rest(x, up), old = [...gone.flatMap(o => o.files || []), ...way.filter(o => o.parts).flatMap(o => (o.files || []).filter(f => long(f) && !o.parts.includes(f)))];
  return {gone, old, given: new Set(way.flatMap(o => (o.parts || []).flatMap(p => p.keys || []))), looks: own.length ? own.some(long) && late(x, up, own) : old.some(long), few: Math.min(450, .05 * engine.settings.context)};
};
async function seek(x, n, signal) { // the passages of all this that go with a question
  const most = engine.settings.context, own = n.files || [], {gone, old, given, looks, few} = far(x, n.up, own), last = path(x, n.up).filter(o => o.role === 'user').at(-1)?.text;
  let words = '';
  // The model knows other words for the same thing, and those of another language.
  if (looks && engine.model.thoughts !== 'own' && stems(n.text).some(w => !VAGUE.has(w))) try {
    const r = await call('/v1/chat/completions', {messages: [{role: 'user', content: `A text begins like this:\n"""\n${[...own, ...old].filter(long)[0].text.slice(0, 600)}\n"""\n\n${last ? `A question about it was: ${last.slice(0, 300)}\n\nThe next question` : 'A question about it'
      }: ${n.text.slice(0, 1000)}\n\nWrite up to 12 single words that a passage with the answer probably contains, in the language of the text. Only the words, separated by commas.`}], max_tokens: 60, temperature: 0, user: x.id, ...(engine.model.thoughts && {reasoning_effort: 'none'})}, signal);
    words = (await r.json()).choices[0].message.content;
  } catch {
    signal.throwIfAborted();
  }
  const files = !own.length ? extracts(old, n.text + ' ' + words, Math.min(2500, .15 * most), true, given) :
    late(x, n.up, own) ? [...own.filter(f => !long(f)), ...extracts(own.filter(long), n.text + ' ' + words, Math.min(PASSAGES, .3 * most))] : own;
  const parts = [...files, ...recall(gone, n.text, few, given)]; // the files may have been read already
  if (parts.some(p => p.keys)) n.parts = parts;
  delete n.seek;
}

const history = (x, up) => {
  const {brief, way} = rest(x, up), most = (engine?.settings?.context || Infinity) - 2048;
  const system = [settings.system.trim() && settings.system, brief && `${BEFORE}\n\n<summary>\n${brief.text}\n</summary>`].filter(Boolean).join('\n\n');
  let size = total(x, up);
  return [...(system ? [{role: 'system', content: system}] : []), ...way.map((o, i) => {
    const gone = size > most && o.parts && i < way.length - 1; // the oldest passages make room
    if (gone) size -= weight(o) - tokens(o.text);
    return {role: o.role, content: gone ? o.text : said(o)};
  })];
};
const effort = () => engine?.model?.thoughts === 'choice' && {reasoning_effort: settings.think ? 'high' : 'none'};
const THOUGHTS = {brief: 1000, deep: 8000}; // after so many tokens of thoughts the answer begins
const ASKS = /emoji|emoticon|faccin[ae]|smil(ey|ie)/i, REFUSES = /\b(non?|senza|niente|togli|without|never|not|don.?t|remove)\b[^.!?\n]{0,30}(emoji|emoticon|faccin|smil)/i;
const sober = (x, up) => !settings.emoji && ![settings.system, ...path(x, up).filter(o => o.role === 'user').map(o => o.text)].some(s => ASKS.test(s) && !REFUSES.test(s)); // no emojis, except for those that somebody wrote
async function* events(r) { // the pieces of a stream
  const from = r.body.pipeThrough(new TextDecoderStream()).getReader();
  for (let rest = ''; ;) {
    const {done, value} = await from.read();
    if (done) return;
    rest += value;
    for (let i; (i = rest.indexOf('\n\n')) >= 0; rest = rest.slice(i + 2)) {
      const line = rest.slice(6, i);
      if (line === '[DONE]') continue;
      const j = JSON.parse(line);
      if (j.error) throw failure(j.error);
      yield j;
    }
  }
}

// The notes about the old messages. The model has them in mind already, so it only has to write. This happens while nobody waits.
let pressing = null; // {talk, stop, words, end}
const crowded = (x, up, more = 0) => total(x, up) + more + Math.min(1500, engine.settings.context / 4) > engine.settings.context;
const pressable = (x, up = x.at) => !!engine?.model && border(rest(x, up).way, engine.settings.context) > 0;
function press(x, up = x.at) { // resolves to whether there is less to read now
  if (pressing) return pressing.end;
  const me = pressing = {talk: x, stop: new AbortController(), words: 0};
  early?.stop.abort();
  me.end = (async () => {
    const most = engine.settings.context;
    for (let done = false; ;) {
      await count(x, up);
      const task = tokens(BRIEF) + 4 * FRAME, space = task + Math.min(2000, .2 * most);
      const {way} = rest(x, up), before = total(x, up), whole = before + space <= most;
      // If the model cannot read all of it at once, the beginning comes first.
      const i = whole ? done && before < .5 * most ? 0 : border(way, most) : way.findLastIndex(o => o.role === 'assistant' && total(x, o.id) + space <= most) + 1, cut = way[i - 1];
      if (!cut) return done;
      const at = whole ? up : cut.id, words = Math.round(Math.max(150, Math.min(900, total(x, at) / 10)));
      const own = new AbortController();
      me.stop.signal.addEventListener('abort', () => own.abort());
      const r = await call('/v1/chat/completions', {messages: [...history(x, at), {role: 'user', content: BRIEF.replace('{0}', words)}], max_tokens: Math.floor(most - total(x, at) - task),
        temperature: 0, stream: true, user: x.id, ...(engine.model.thoughts === 'choice' && {reasoning_effort: 'none'})}, own.signal);
      let text = '';
      for await (const j of events(r)) {
        text += j.choices?.[0]?.delta?.content || '';
        me.words = text.split(/\s+/).length;
        if (text.length > 24 * words) { // it does not find an end
          own.abort();
          break;
        }
        if (me.show) me.show();
      }
      if (!text.trim()) return done;
      cut.brief = {text: text.trim(), before, after: 0, time: Date.now()};
      await count(x, up);
      cut.brief.after = total(x, up);
      done = true;
      delete x.unpressed;
      write(x);
    }
  })().catch(e => {
    if (!me.stop.signal.aborted) me.problem = reason(e);
    return false;
  }).finally(() => {
    pressing = null;
    awake();
    if (me.problem) x.unpressed = Math.max(x.unpressed || 0, Date.now()); // not again at once
    if (talk !== x) return;
    folded(x);
    if (me.problem) log.append(h('p', {class: 'm problem'}, t('failedpress', me.problem)));
    follow();
    buttons();
    foresee(); // the new beginning is read ahead, too
  });
  awake();
  folded(x);
  if (talk === x) (follow(), buttons());
  return me.end;
}
const tend = x => settings.press && !live.size && !pressing && engine?.model && Date.now() - (x.unpressed || 0) > 6e5 && total(x, x.at) > settings.press * engine.settings.context && pressable(x) && press(x);

// How many tokens the texts of a conversation have, and all of it. counted: the last result.
let counted = {};
const sign = (x, at = x.at) => [x.id, at, x.nodes[at]?.text.length, rest(x, at).brief?.time, settings.system.length, engine?.model?.file].join();
async function count(x, at = x.at) {
  if (count.file !== engine.model.file) (sizes.clear(), count.file = engine.model.file);
  const {brief, way} = rest(x, at), mark = sign(x, at), messages = history(x, at);
  const texts = [...new Set([settings.system, BRIEF, BEFORE, brief?.text, ...way.flatMap(o => [filed(o), o.text])])].filter(s => s && !sizes.has(s));
  const r = messages.length ? await (await call('/engine/tokens', {messages, texts, ...effort()})).json() : {tokens: [], prompt_tokens: 0};
  if (count.file !== engine?.model?.file) return;
  texts.forEach((s, i) => sizes.set(s, r.tokens[i]));
  counted = {mark, total: r.prompt_tokens};
}

// While somebody writes a question, the model reads what comes before it: the chat, the files, and the old passages that the
// words so far ask for. So the answer begins at once.
let early = null;
const covers = (text, e) => text.startsWith(e.text.slice(0, -3)); // all but "}]
function foresee() {
  if (!engine?.model || !talk || live.size || pressing || shopping() || !files.every(f => f.ready)) return;
  const all = files.filter(f => f.text), own = late(talk, talk.at, all) ? [] : all, {gone, given, looks, few} = far(talk, talk.at, all), back = looks || all.length ? [] : recall(gone, $('text').value, few, given);
  const id = JSON.stringify([talk.id, talk.at, engine.model.file, own.map(f => f.name), effort(), rest(talk, talk.at).brief?.time, back.map(p => p.keys)]);
  if (early?.id === id) return;
  if (settings.press && crowded(talk, talk.at, own.reduce((n, f) => n + tokens(f.text), 0)) && pressable(talk)) return press(talk);
  const text = JSON.stringify([...history(talk, talk.at), {role: 'user', content: said({files: [...own, ...back], text: ''})}]);
  const last = early && !early.over && (covers(text, early) ? early.end : early.stop.abort()); // another file has come: go on
  const me = early = {id, text, files: own, stop: new AbortController(), over: true};
  if (text.length < 2500) return; // it takes no time
  me.over = false;
  me.end = (async () => {
    await last;
    const r = await call('/v1/chat/completions', {messages: JSON.parse(text), max_tokens: 0, stream: true, stream_options: {include_progress: true}, user: talk.id, ...effort()}, me.stop.signal);
    for await (const j of events(r)) if (j.progress) (me.progress = j.progress, me.show ? me.show() : tell());
    me.read = true;
  })().catch(() => {}).finally(() => {
    me.over = true;
    tell();
    awake();
  });
  tell();
  awake();
}
async function catchUp(text, me, n) { // waits for the rest if the question begins like this
  const e = early;
  if (!e || e.over) return;
  if (!covers(text, e)) return e.stop.abort();
  e.show = () => (me.progress = e.progress, paint(n));
  e.show();
  const left = () => e.stop.abort();
  me.stop.signal.addEventListener('abort', left);
  await e.end;
  me.stop.signal.throwIfAborted();
}

// Is there no room for this question and an answer?
const narrow = (x, up) => settings.press && crowded(x, up.up, tokens(up.text) + (up.seek ? Math.min(PASSAGES, tokens(filed(up))) : tokens(filed(up))));
async function clear(x, up, me, n) { // before an answer
  const need = () => narrow(x, up), left = () => pressing?.stop.abort();
  if (pressing && (pressing.talk !== x || !need())) left(); // there is. The notes can wait
  me.stop.signal.addEventListener('abort', left);
  me.clears = !!need();
  paint(n);
  await pressing?.end;
  me.stop.signal.throwIfAborted();
  if (need() && await press(x, up.up)) up.seek = me.seeks = true; // it may ask for something from the old messages
  me.stop.signal.throwIfAborted();
  me.clears = false;
}

async function answer(x, up, first, more) { // more: this answer goes on
  const n = more || put(x, up.id, 'assistant', {model: engine?.model?.file}), stop = new AbortController(), at = {begun: null};
  const wait = new Promise(done => at.begun = done), me = {stop, start: performance.now(), seeks: up.seek};
  n.cut = n.halt = n.problem = undefined;
  live.set(n, me);
  awake();
  if (talk === x) draw();
  (async () => {
    if (total(x, up.id) > .4 * engine?.settings?.context) await count(x, up.id).catch(() => {}); // near the end an estimate is not enough
    if (pressing || narrow(x, up)) await clear(x, up, me, n);
    if (up.seek) {
      await seek(x, up, stop.signal);
      me.seeks = false;
      if (talk === x) draw();
    }
    const seed = settings.seed === '' ? {} : {seed: Number(settings.seed) + (first ? 0 : n.id)}, messages = history(x, up.id);
    await catchUp(JSON.stringify(messages), me, n);
    const r = await call('/v1/chat/completions', {
      messages: more ? [...messages, {role: 'assistant', content: n.text}] : messages, continue_final_message: !!more,
      stream: true, stream_options: {include_usage: true, include_progress: true}, user: x.id, temperature: settings.temperature, top_p: settings.top_p,
      top_k: settings.top_k, ...(settings.max_tokens && {max_tokens: settings.max_tokens}), thinking_budget: settings.deep ? THOUGHTS.deep : THOUGHTS.brief, ...(sober(x, up.id) && {emoji: false}), ...seed, ...effort(),
    }, stop.signal);
    for await (const j of events(r)) {
      const delta = j.choices?.[0]?.delta;
      if (j.progress) me.progress = j.progress;
      if (delta?.reasoning_content) {
        n.thoughts = (n.thoughts || '') + delta.reasoning_content;
        me.thinking ||= performance.now();
      }
      if (delta?.content) {
        n.text += delta.content;
        if (me.thinking && !n.spent) n.spent = Math.round((performance.now() - me.thinking) / 1000);
      }
      if (delta?.content || delta?.reasoning_content) at.begun();
      if (j.choices?.[0]?.finish_reason === 'length') n.cut = true;
      if (j.usage) n.use = {...j.usage, ...j.zerodram};
      paint(n);
    }
    const u = n.use, old = settings.rates?.[n.model];
    if (u?.completion_tokens > 40 && settings.count < 2 && live.size < 2) (settings.rates = {...settings.rates, [n.model]: old ? .7 * old + .3 * rate(u) : rate(u)}, keep());
  })().catch(e => {
    if (e.name === 'AbortError') n.halt = true;
    else n.problem = reason(e);
  }).finally(() => {
    at.begun();
    live.delete(n);
    awake();
    write(x);
    if (talk === x) draw();
    list();
    poll();
    if (n.problem || next(x) || n.halt) return;
    const go = up.up && spilt(n) && settings.press;
    count(x).catch(() => {}).then(() => live.size || pressing ? 0 : go ? further(x, up, n) : tend(x));
  });
  return wait;
}

const spilt = n => n.cut && engine?.settings && n.use?.total_tokens >= engine.settings.context - 1; // the answer has filled the conversation
async function further(x, up, n) { // it goes on after the old messages have made room
  if (await press(x, up.up)) answer(x, up, true, n.text ? n : undefined);
}

async function ask(x, up) { // as many answers as wanted. The others start when the first one has read the text
  const count = settings.count;
  await answer(x, up, true);
  for (let i = 1; i < count; i++) answer(x, up);
  const all = versions(x, x.nodes[x.at]);
  x.at = all.at(-count)?.id ?? x.at;
  if (talk === x) draw();
}

const lines = new Map(); // conversation -> messages that wait for the end of the answer that is being written
function send() {
  if (!ready()) return;
  const m = {text: $('text').value.trim(), own: files.filter(f => f.text).map(({name, text, pages, picture, thumb}) => ({name, text, pages, picture, thumb}))};
  files = [];
  $('text').value = '';
  size();
  chosen();
  down = true;
  if (!writing(talk).length) return submit(talk, m);
  lines.set(talk, [...(lines.get(talk) || []), m]);
  draw();
}
function submit(x, {text, own}) {
  const up = put(x, x.at, 'user', question(x, x.at, text, own));
  x.title ||= headline(text || own[0].name);
  talks.set(x.id, x);
  write(x);
  ask(x, up);
  list();
}
function next(x) { // the first one that waits. Returns whether there is one
  const [m, ...others] = lines.get(x) || [];
  if (!m || writing(x).length) return !!m;
  lines.set(x, others);
  submit(x, m);
  return true;
}
function queued(x, m) {
  const out = back => () => {
    lines.set(x, lines.get(x).filter(o => o !== m));
    if (back) {
      $('text').value = [m.text, $('text').value].filter(Boolean).join('\n');
      files = [...files, ...m.own.map(f => ({...f, ready: true, stop: new AbortController()}))];
      size();
      chosen();
      $('text').focus();
    }
    draw();
  };
  return h('article', {class: 'm user waits'}, m.own.length > 0 && h('div', {class: 'files'}, m.own.map(chip)), m.text && h('div', {class: 'said'}, m.text), h('div', {class: 'tools many'}, h('span', {class: 'small'}, t('waits')), tool('edit', t('edit'), out(true)), tool('close', t('remove'), out(false))));
}
const rate = u => (u.completion_tokens - 1) / Math.max(1e-3, (u.total_ms - u.first_ms) / 1000); // tokens per second
const writing = x => [...live.keys()].filter(n => x.nodes[n.id] === n);
const stopping = () => {
  const now = writing(talk);
  now.forEach(n => live.get(n).stop.abort());
  return now.length;
};

// ----------------------------------------------------------------------------------------------------------- the thread
let down = true, due = new Set();
const log = $('log');
log.onscroll = () => down = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
const follow = () => down && (log.scrollTop = log.scrollHeight);
function paint(n) { // at the next frame
  if (!due.size) requestAnimationFrame(() => {
    due.forEach(n => shown.get(n)?.update());
    due.clear();
    follow();
  });
  due.add(n);
}

// Reads an answer aloud, except code. Another click ends it. Only voices of this computer: others would get the text.
const speech = window.speechSynthesis, voices = () => speech ? speech.getVoices().filter(v => v.localService) : [];
const COMMON = {en: 'the and of to is that with for you are', it: 'il che di è per una sono con non la', fr: 'le et est les des que pour une dans vous', de: 'der und die das ist nicht mit ein zu sie',
  es: 'el que los es por una con para las más', pt: 'o que não uma os é com para mais são'};
let speaker = null;
voices(); // some browsers load them now
function hush() {
  if (!speaker) return;
  speaker.replaceChildren(icon('voice'));
  speaker = null;
  speech.cancel();
}
function aloud(body, button) {
  const old = speaker;
  hush();
  if (old === button) return;
  const parts = [...body.querySelectorAll('p, li, h1, h2, h3, h4, h5, h6, td, th')].filter(e => !e.querySelector('p, li')).map(e => e.innerText.trim()).filter(Boolean);
  const words = parts.join(' ').toLowerCase().split(/[^\p{L}]+/u), often = Object.entries(COMMON).map(([k, v]) => [words.filter(w => v.split(' ').includes(w)).length, k]);
  const lang = Math.max(...often.map(x => x[0])) ? often.sort((a, b) => b[0] - a[0])[0][1] : LANG, own = voices();
  if (!parts.length) return;
  speaker = button;
  button.replaceChildren(icon('stop'));
  parts.forEach((s, i) => {
    const u = new SpeechSynthesisUtterance(s);
    u.lang = lang;
    if (speech.getVoices().length > own.length) u.voice = own.find(v => v.lang.startsWith(lang)) || own[0];
    if (i === parts.length - 1) u.onend = u.onerror = () => speaker === button && hush();
    speech.speak(u);
  });
}

function message(x, n) {
  const all = versions(x, n), place = all.indexOf(n), go = i => () => {
    x.at = last(x, all[i]);
    down = false;
    draw();
    write(x);
  };
  const which = all.length > 1 && h('span', {class: 'which'}, tool('left', t('before'), go(place - 1), {disabled: !place}), `${place + 1}/${all.length}`, tool('right', t('next'), go(place + 1), {disabled: place === all.length - 1}));
  const copier = tool('copy', t('copy'), () => copy(n.text, copier));
  if (n.role === 'user') {
    const text = h('div', {class: 'said'}, n.text), box = h('article', {class: 'm user'},
      n.files && h('div', {class: 'files'}, n.files.map(chip)), n.text && text, n.parts?.some(p => p.keys) && given(n.parts.filter(p => p.keys)),
      h('div', {class: 'tools' + (which ? ' many' : '')}, which, copier, tool('edit', t('edit'), () => edit(x, n, box))));
    return {box, update() {}};
  }
  const body = h('div', {class: 'text'}), before = h('div'), foot = h('div', {class: 'tools'}), box = h('article', {class: 'm assistant'}, before, body, foot);
  const work = h('span', {class: 'busy small', role: 'status'}, spin(), h('span')), speak = tool('voice', t('aloud'), () => aloud(body, speak));
  let state = '', details = null, touched = false, warning = null;
  const update = () => {
    const me = live.get(n), now = me ? n.text ? 'text' : n.thoughts ? 'thoughts' : me.progress?.total > 500 ? 'reading' : 'wait' : 'done';
    if (n.thoughts) {
      if (!details) {
        details = h('details', {class: 'thoughts', open: !!me && !n.text}, h('summary', {onclick: () => touched = true}), h('div', {class: 'text'}));
        before.replaceChildren(details);
      }
      details.firstChild.textContent = now === 'thoughts' ? t('thinking') + '…' : t('thoughts') + (n.spent ? ` · ${number(n.spent)} s` : '');
      if (details.open || !me) render(details.lastChild, n.thoughts.trim());
      if (state === 'thoughts' && now !== 'thoughts' && !touched) details.open = false;
    } else if (now === 'reading') {
      const {done, total} = me.progress;
      if (state !== now) before.replaceChildren(h('div', {class: 'wait small'}, h('span'), h('div', {class: 'track'}, h('i'))));
      before.querySelector('span').textContent = t('reading', number(done), number(total));
      before.querySelector('i').style.width = done / total * 100 + '%';
    } else if (state !== now) before.replaceChildren();
    render(body, n.text);
    if (now === 'done') {
      const u = n.use, facts = [];
      if (u) {
        facts.push(t('tokens', number(u.completion_tokens)));
        if (u.completion_tokens > 1) facts.push(t('speed', number(rate(u), 1)));
        facts.push(t('first', span(u.first_ms)));
        if (u.experts) facts.push(t('found', number(100 * (1 - u.experts_read / u.experts))));
      }
      foot.replaceChildren(...[which, copier, tool('again', t('again'), () => {
        down = true;
        answer(x, x.nodes[n.up]);
      }), n.text && voices().length > 0 && speak, h('span', {class: 'small'}, facts.join(' · '))].filter(Boolean));
      const full = u && engine?.settings && u.total_tokens >= engine.settings.context - 1, note = n.problem || (n.cut ? t(full ? 'full' : 'cut') : n.halt && t('halted')), room = full && n.id === x.at && pressable(x, x.nodes[n.up]?.up);
      warning?.remove();
      if (note) body.after(warning = h('p', {class: n.problem || full ? 'problem' : 'small'}, note, n.text && !full && n.id === x.at && (n.cut || n.halt) && [' ', h('button', {type: 'button', class: 'link', onclick: () => {
        down = true;
        answer(x, x.nodes[n.up], true, n);
      }}, t('goon'))], room && [' ', h('button', {type: 'button', class: 'link', onclick: () => further(x, x.nodes[n.up], n)}, t('andgo'))]));
    } else if (state !== now || now === 'wait') {
      work.lastChild.textContent = now === 'wait' ? t(me.clears ? 'pressing' : me.seeks ? 'search' : engine?.model?.experts ? 'seek' : 'asked') + '…' : '';
      if (!work.parentNode) foot.replaceChildren(...[work, which].filter(Boolean));
    }
    state = now;
  };
  update();
  return {box, update};
}

function notes(x, n) { // the model reads these instead of what is above
  const text = h('div', {class: 'text'}), b = n.brief;
  return h('details', {class: 'brief', ontoggle: () => text.firstChild || render(text, b.text)}, h('summary', {}, icon('press'), h('span', {}, t('pressed', number(b.before), number(b.after)))), text,
    h('button', {type: 'button', class: 'link', onclick: () => {
      delete n.brief;
      x.unpressed = 1e15; // only when there is no more room
      write(x);
      draw();
    }}, t('unpress')));
}
function folded(x) { // shows where a conversation was compressed, and that it is being done
  if (talk !== x || shopping()) return;
  $('pressing')?.remove();
  log.querySelectorAll('.brief').forEach(e => e.remove());
  for (const n of path(x)) if (n.brief) shown.get(n)?.box.after(notes(x, n));
  if (pressing?.talk === x && !writing(x).length) log.append(strip());
}
function strip() { // the notes are being written
  const me = pressing, much = h('span', {class: 'num'}), box = h('div', {id: 'pressing', class: 'busy small', role: 'status'}, spin(), h('span', {}, t('pressing') + '… ', much), h('button', {type: 'button', class: 'link', onclick: () => me.stop.abort()}, t('stop')));
  me.show = () => much.textContent = me.words ? t('wordsof', number(me.words)) : '';
  me.show();
  return box;
}

function edit(x, n, box) {
  const field = h('textarea', {class: 'said', rows: Math.min(12, n.text.split('\n').length + 1)});
  field.value = n.text;
  const done = () => {
    const up = put(x, n.up, 'user', question(x, n.up, field.value.trim(), n.files || []));
    down = true;
    ask(x, up);
  };
  field.onkeydown = e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) (e.preventDefault(), done());
    if (e.key === 'Escape') draw();
  };
  box.classList.add('editing');
  box.replaceChildren(field, h('div', {class: 'tools many'}, tool('close', t('close'), draw), tool('up', t('send'), done)));
  field.focus();
}

let view = 'talk'; // or 'models'
let coming = null; // the file of the model that is being opened
const opening = () => !engine?.model && (!engine || engine.opening || (!stock && !!settings.model)); // or will be in a moment
const shopping = () => view === 'models' || (!engine?.model && !opening() && !path(talk).length);
function draw() {
  const way = path(talk), top = log.scrollTop, shop = shopping();
  shown.clear();
  $('main').className = shop ? 'models' : way.length ? '' : 'empty';
  $('shop').classList.toggle('now', shop);
  if (shop) log.replaceChildren(shelves());
  else if (!way.length) log.replaceChildren(welcome());
  else {
    log.replaceChildren(...way.map(n => {
      const m = message(talk, n);
      shown.set(n, m);
      return m.box;
    }), ...(lines.get(talk) || []).map(m => queued(talk, m)));
    folded(talk);
  }
  log.scrollTop = top;
  if (!shop) follow();
  named();
  buttons();
}
function go(where) {
  view = where;
  if (innerWidth <= WIDE.side) layout({side: false});
  draw();
  list();
  restock();
}

function welcome() {
  const hour = new Date().getHours();
  if (!engine?.model) { // the logo turns until it is there
    const file = coming || settings.model, m = file && known(file), say = m ? [t('inside', amount(m.weights), bytes(m.bytes))] : [];
    if (m?.weights > 2e10) say.push(t('lazy'), t('slow'));
    return h('div', {id: 'start', role: 'status'}, spin(), h('h1', {}, file ? t('opens', title(file)) + '…' : 'ZeroDRAM'), h('p', {class: 'say small num'}, say.map(x => h('span', {}, x))));
  }
  const box = h('div', {id: 'start'}, h('h1', {}, logo(), WORDS[LANG].greet[hour < 5 || hour > 17 ? 2 : hour > 12 ? 1 : 0]), h('p', {class: 'small num', id: 'state'}));
  compare(box);
  return box;
}
const mapped = e => e.settings.memory || e.memory.weights_held || e.memory.gpu ? 0 : e.model.bytes; // no limit: the system holds the file in its cache
const taken = e => e.memory.process + mapped(e);
const compare = box => { // how large the model is, and how little memory it takes
  const m = engine?.model, line = box?.querySelector('#state');
  if (line) line.textContent = m ? title(m.file) + ' · ' + t('state', amount(m.weights), bytes(taken(engine))) : '';
};

// ---------------------------------------------------------------------------------------------------------- the models
let stock = null; // what can be downloaded and what is there
const known = file => stock?.models.find(m => m.file === file);
const title = file => known(file)?.name || (engine?.model?.file === file && engine.model.note?.source) || file.replace(/\.zdram$/, '');
const moving = m => m.state === 'loading' || m.state === 'checking';
const goal = m => m.limit ? Math.min(m.limit, m.bytes) : m.bytes; // how much of it will be on the disk
async function restock() {
  clearTimeout(restock.timer);
  try {
    const [a, b] = await Promise.all(['/library', '/engine/models'].map(async p => (await call(p)).json())), before = stock;
    const sign = s => s && JSON.stringify([s.models.map(m => [m.state, m.error, usable(m)]), s.files]);
    const place = f => a.models.findIndex(m => m.file === f.file) >>> 0; // those of the list first
    stock = {...a, files: b.models.sort((x, y) => place(x) - place(y))};
    if (sign(before) !== sign(stock)) shopping() || !engine?.model && !path(talk).length ? draw() : panel(false);
    progress();
    if (!before && engine && !engine.model && !engine.opening && !engine.fixed && b.models.some(f => f.file === settings.model)) use(settings.model); // as last time
    const fresh = before && a.models.find(m => m.state === 'here' && before.models.some(o => o.id === m.id && moving(o)));
    if (fresh) app?.postMessage('ready');
    if (fresh && engine && !engine.model && !engine.opening) use(fresh.file); // the first one
    else if (fresh?.copy && fresh.file === engine?.model?.file) change({model: fresh.file}); // another file is there now
    awake();
  } catch {}
  const quick = stock?.models.some(moving);
  if (quick || shopping()) restock.timer = setTimeout(restock, quick ? 700 : 4000);
}
const advised = () => stock.models.find(m => m.good <= (engine?.computer?.memory || 8e9) * .75 && (m.state === 'here' || stock.free < 0 || stock.free + m.done > m.bytes));
const clock = s => s < 90 ? number(Math.ceil(s)) + ' s' : s < 5400 ? number(Math.round(s / 60)) + ' min' : number(s / 3600, 1) + ' h';
function progress() {
  const all = stock.models.filter(moving);
  for (const m of all) {
    const card = document.querySelector(`[data-id="${CSS.escape(m.id)}"]`);
    if (!card) continue;
    card.querySelector('.track i').style.width = m.done / goal(m) * 100 + '%';
    card.querySelector('.how').textContent = (m.state === 'checking' ? t('checking') + ' · ' : m.copy ? t(tight(m) ? 'tightens' : 'lightens') + ' · ' : '') + `${bytes(m.done)} / ${bytes(goal(m))}` + (m.speed ? ` · ${bytes(m.speed)}/s · ${t('left', clock((goal(m) - m.done) / m.speed))}` : m.dry ? ' · ' + t('dry') : '');
  }
  const done = all.reduce((n, m) => n + m.done, 0), whole = all.reduce((n, m) => n + goal(m), 0);
  const share = whole ? number(Math.floor(done / whole * 100)) + '%' : '';
  $('loading').textContent = share;
  if (share !== (progress.last || '')) app?.postMessage('load' + (progress.last = share)); // for the icon of the app
}
function awake() { // the computer does not go to sleep while there is work
  const work = !!(live.size || pressing || stock?.models.some(moving) || early && !early.over);
  if (work !== !!awake.now) app?.postMessage((awake.now = work) ? 'busy' : 'idle');
}
async function order(what) {
  try {
    await call('/library', what);
  } catch (e) {
    show(t('failed'), h('div', {class: 'in'}, h('p', {class: 'problem'}, reason(e))));
  }
  restock();
}
function use(file) {
  if ($('box').open) $('box').close();
  view = 'talk';
  if (file === engine?.model?.file) draw();
  else {
    coming = file;
    change({model: file});
  }
}
const plain = (label, onclick, main) => h('button', {type: 'button', class: main ? 'main' : 'plain', onclick}, label);
function erase(file, name, size, mine) {
  show(t('erase'), h('div', {class: 'in'}, h('p', {}, t(mine ? 'erasemine' : 'erasing', name, bytes(size))), h('div', {class: 'acts'}, plain(t('close'), () => $('box').close()), plain(t('remove'), () => {
    $('box').close();
    order({remove: file}).then(poll);
  }, true))));
}
const lightest = m => (m.light || '').split(' ').filter(Boolean).map(s => s.split(':').map(Number)); // measured: GB, how often the same word
const packed = m => lightest(m)[0]?.[1] === 100; // the same weights
const tight = m => packed(m) && m.copy >= lightest(m)[0][0] * 1e9;
const ways = (m, first) => h('div', {class: 'pick', role: 'radiogroup', 'aria-label': t('size')}, ...[[packed(m) ? 'packed' : 'lighter', resize], ['partial', partly]].map(([name, f], i) =>
  h('button', {type: 'button', role: 'radio', 'aria-checked': String(first === !i), onclick: () => f(m)}, t(name))));
function resize(m) { // a lighter copy, or only the experts that are used most stay on the disk
  const rows = lightest(m), all = Object.entries(WORDS[LANG].subjects), picked = new Set(m.kinds || [LANG, 'en', 'code', 'math'].filter(k => all.some(x => x[0] === k)));
  if (!rows.length) return partly(m);
  const same = packed(m);
  const free = stock.free < 0 ? 1 / 0 : (stock.free + (m.state === 'here' && !m.copy ? 0 : m.done) - stock.spare) / 1e9; // GB
  const out = h('p', {class: 'big num'}), says = h('p', {class: 'small'}), field = h('input', {type: 'range', min: rows[0][0], max: rows.at(-1)[0], step: 1, 'aria-label': t('size')}), go = plain(t(m.done ? 'apply' : 'download'), () => {
    $('box').close();
    order({light: m.id, bytes: +field.value * 1e9, kinds: same ? [] : [...picked]}).then(poll);
  }, true);
  field.value = m.copy ? m.copy / 1e9 : Math.min(rows[rows.length >> 1][0], Math.floor(free));
  (field.oninput = () => {
    const x = +field.value, i = Math.max(1, rows.findIndex(r => r[0] >= x)), [a, b] = [rows[i - 1], rows[i] || rows[i - 1]], often = a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0] || 1);
    out.textContent = t('ondisk', bytes(x * 1e9), bytes(m.bytes));
    says.textContent = (same ? t('packhint') : t('lighthint') + ' ' + t('agrees', number(Math.floor(often)))) + (x > free ? ' ' + t('noroom', bytes((x - free) * 1e9)) : '');
    go.disabled = x > free;
  })();
  show(t('size') + ' · ' + title(m.file), h('div', {class: 'in'}, ways(m, true), out, !same && field, says, !same && m.subjects && [h('p', {}, t('subject')), h('div', {class: 'kinds', role: 'group', 'aria-label': t('subject')}, ...all.map(([k, name]) =>
    h('button', {type: 'button', 'aria-pressed': String(picked.has(k)), onclick: e => e.target.setAttribute('aria-pressed', !picked.delete(k) && !!picked.add(k))}, name)))],
  m.state === 'here' && !m.copy ? '' : h('p', {class: 'small'}, t('passes', bytes(m.bytes))), h('div', {class: 'acts'}, plain(t('close'), () => $('box').close()), go)));
}
function partly(m) { // of the experts only those that are used most stay on the disk
  const base = m.start || m.base || 0, size = i => i === 20 ? m.bytes : Math.round(base + (m.bytes - base) * i / 20), hint = h('p', {class: 'small'}), out = h('p', {class: 'big num'});
  const most = Math.max(8, Math.min(20, Math.floor((m.done + stock.free - stock.spare - base) / (m.bytes - base) * 20))), field = h('input', {type: 'range', min: 8, max: stock.free < 0 || stock.free + m.done > m.bytes ? 20 : most, step: 1, 'aria-label': t('size')});
  field.value = m.limit ? Math.round((m.limit - base) / (m.bytes - base) * 20) : 20;
  (field.oninput = () => {
    out.textContent = t('ondisk', bytes(size(+field.value)), bytes(m.bytes));
    hint.textContent = +field.value === 20 ? t('allofit', bytes(m.bytes)) : t('sizehint');
  })();
  show(t('size') + ' · ' + title(m.file), h('div', {class: 'in'}, lightest(m).length > 0 && ways(m, false), out, field, hint, h('div', {class: 'acts'}, plain(t('close'), () => $('box').close()), plain(t(m.done ? 'apply' : 'download'), () => {
    $('box').close();
    const what = {get: m.id, disk: +field.value === 20 ? 0 : size(+field.value)};
    if (m.file === engine?.model?.file && m.state === 'here' && what.disk) change(what, '/library').then(restock); // the engine opens it again
    else order(what).then(poll);
  }, true))));
}
const about = n => bytes(n).replace(/[.,]0+(?= )/, '');
const usable = m => !m.id || m.state === 'here' || m.ready && m.done > m.bytes * .75; // before that too much would have to come first
function card(m) { // of the list, or a file that nobody knows
  const now = engine?.model?.file === m.file, best = advised(), here = !m.id || m.state === 'here', short = m.id && stock.free >= 0 ? m.bytes - m.done - stock.free : 0, fixed = engine?.fixed, load = plain(t(m.state === 'part' ? 'resume' : 'download'), () => m.copy ? order({light: m.id, bytes: m.copy, kinds: m.kinds}) : short > 0 && lightest(m).length ? resize(m) : order({get: m.id}), !engine?.model && m === (best || stock.models[0]));
  const most = m.done + stock.free - stock.spare, part = short > 0 && m.experts && most > m.bytes * .75, held = !here && m.limit && m.done > goal(m) * .97; // only the experts that are used most
  const uses = now ? h('span', {class: 'using'}, icon('done'), t('using')) : usable(m) && plain(t('use'), () => use(m.file), here || held);
  load.disabled = short > 0 && !part && !m.copy && !lightest(m).length;
  return h('article', {class: 'card', 'data-id': m.id}, h('div', {class: 'grow'}, h('h3', {}, title(m.file), m.maker && h('span', {class: 'small'}, m.maker), m === best && h('span', {class: 'advised'}, t('advised'))), m.id && h('p', {}, m[LANG] || m.en),
    h('p', {class: 'small num'}, m.id ? [m.weights && t('ofweights', amount(m.weights)) + ' · ', t('needs', bytes(m.bytes), about(m.least), about(m.good)), ' · ', m.origin ? link(m.origin, m.licence) : m.licence] : bytes(m.bytes), (here || now) && settings.rates?.[m.file] && ' · ' + t('rated', number(settings.rates[m.file]))),
    moving(m) && [h('div', {class: 'track'}, h('i')), h('p', {class: 'small num how'})], m.copy > 0 && h('p', {class: 'small num'}, t(tight(m) ? 'tightcopy' : 'lightcopy', bytes(m.copy), bytes(m.bytes))), m.state === 'part' && h('p', {class: 'small num'}, held ? t('partly', bytes(m.done), bytes(m.bytes)) : `${t('stopped')} · ${bytes(m.done)} / ${bytes(goal(m))}`),
    m.error ? h('p', {class: 'problem'}, m.error) : here || held ? '' : usable(m) && m.state !== 'checking' ? h('p', {class: 'small'}, t('already')) : !moving(m) && short > 0 && h('p', {class: 'small'}, part ? t('partroom', bytes(most)) : t('noroom', bytes(short)))),
  !fixed && h('div', {class: 'acts'}, here || held ? [uses, m.experts && tool('tune', t('size'), () => resize(m)), tool('bin', t('erase'), () => erase(m.file, title(m.file), m.done || m.bytes, !m.id))]
    : moving(m) ? [uses, tool('pause', t('pause'), () => order({stop: m.id}))] : [uses, load, m.experts && tool('tune', t('size'), () => resize(m)), m.state === 'part' && tool('bin', t('erase'), () => order({remove: m.file}))]));
}
function shelves() {
  const box = h('div', {class: 'shop'}), first = stock && !stock.files.length;
  if (!stock) return box;
  const mine = stock.files.filter(f => !known(f.file));
  box.append(h('h1', {}, first ? t('begin') : t('models')), h('p', {class: 'small'}, first ? t('beginhint') + ' ' : '', stock.free >= 0 ? t('room', bytes(stock.free)) : '', app ? [' · ', h('button', {type: 'button', class: 'link', onclick: () => app.postMessage('folder')}, t('folder'))] : ''),
    ...stock.models.map(card), ...(mine.length ? [h('h2', {}, t('mine')), ...mine.map(card)] : []), engine?.fixed ? h('p', {class: 'small'}, t('fixed')) : '');
  requestAnimationFrame(progress);
  return box;
}
function menu(from, ...inner) { // above or below the button that opens it
  const box = h('div', {class: 'menu', role: 'menu'}, ...inner), at = from.getBoundingClientRect(), away = e => {
    if (e.type === 'keydown' ? e.key !== 'Escape' : box.contains(e.target) && !e.target.closest('button')) return;
    box.remove();
    removeEventListener('click', away, true);
    removeEventListener('keydown', away, true);
    if (e.type === 'keydown') (e.stopPropagation(), from.focus());
    else if (from.contains(e.target)) e.stopPropagation(); // the same button closes it
  };
  document.body.append(box);
  box.style.left = Math.max(12, Math.min(at.right - box.offsetWidth, innerWidth - box.offsetWidth - 12)) + 'px';
  if (at.top > innerHeight - at.bottom) box.style.bottom = innerHeight - at.top + 6 + 'px';
  else box.style.top = at.bottom + 6 + 'px';
  addEventListener('click', away, true);
  addEventListener('keydown', away, true);
  box.querySelector('button')?.focus();
}
async function choose() {
  await restock();
  const now = engine?.model?.file, busy = !!live.size || engine?.fixed;
  menu($('model'), (stock?.files || []).map(f => h('button', {type: 'button', role: 'menuitem', disabled: busy && f.file !== now, title: busy && !engine.fixed ? t('busy') : '', onclick: () => use(f.file)},
    h('span', {class: 'grow'}, h('b', {}, title(f.file)), h('span', {class: 'small num'}, [known(f.file)?.maker, bytes(f.bytes)].filter(Boolean).join(' · '))), f.file === now && icon('done'))),
  stock?.files.length ? h('hr') : '', h('button', {type: 'button', role: 'menuitem', onclick: () => go('models')}, h('span', {class: 'grow'}, t('more')), icon('right')));
}

// ----------------------------------------------------------------------------------------------------------- the sides
function select(x) {
  if (x !== talk) {
    early?.stop.abort();
    hush();
  }
  talk = x;
  view = 'talk';
  down = true;
  if (innerWidth <= WIDE.side) layout({side: false});
  draw();
  list();
  $('text').focus();
}
function list() {
  const word = ($('find')?.value || '').toLowerCase(), now = Date.now(), midnight = new Date().setHours(0, 0, 0, 0), out = [];
  let group = '';
  for (const x of [...talks.values()].filter(x => !x.temporary).sort((a, b) => b.time - a.time)) {
    if (word && !x.title.toLowerCase().includes(word) && !Object.values(x.nodes).some(n => n.text.toLowerCase().includes(word))) continue;
    const g = x.time >= midnight ? 'today' : now - x.time < 6048e5 ? 'week' : 'older';
    if (g !== group) out.push(h('h2', {}, t(group = g)));
    const name = h('button', {type: 'button', title: x.title, onclick: () => select(x), ondblclick: () => rename(x, name)}, x.title);
    out.push(h('div', {class: 'talk' + (x === talk && !shopping() ? ' now' : '')}, name, tool('edit', t('rename'), () => rename(x, name)), tool('save', t('export'), () => save(x)), tool('bin', t('remove'), () => {
      writing(x).forEach(n => live.get(n).stop.abort());
      if (pressing?.talk === x) pressing.stop.abort();
      talks.delete(x.id);
      if (store) shelf().delete(x.id);
      x.temporary = true;
      x === talk ? select(fresh()) : list();
    })));
  }
  $('talks').replaceChildren(...out);
}
const named = () => {
  document.title = talk.title ? talk.title + ' · ZeroDRAM' : 'ZeroDRAM';
  $('title').textContent = shopping() ? '' : talk.title;
};
function rename(x, name) {
  const field = h('input', {class: 'grow', value: x.title, 'aria-label': t('rename')});
  const done = () => {
    x.title = field.value.trim() || x.title;
    write(x);
    list();
    named();
  };
  field.onblur = done;
  field.onkeydown = e => e.key === 'Enter' ? field.blur() : e.key === 'Escape' && list();
  name.replaceWith(field);
  field.select();
}
function save(x) {
  const text = '# ' + x.title + '\n\n' + path(x).map(n => (n.role === 'user' ? '## ' : '') + (n.role === 'user' ? said(n) : n.text)).join('\n\n') + '\n';
  const a = h('a', {download: x.title.replace(/[^\p{L}\p{N} _-]/gu, '').slice(0, 40).trim() + '.md', href: URL.createObjectURL(new Blob([text], {type: 'text/markdown'}))});
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const WIDE = {side: 760, engine: 1120}, open = {}; // with less room a panel covers the page, and is closed at the start
function layout(change) {
  Object.assign(open, change);
  for (const k in change) if (innerWidth > WIDE[k]) settings[k === 'engine' ? 'panel' : k] = open[k];
  $('app').className = (open.side ? '' : 'noside ') + (open.engine ? '' : 'noengine');
  $('sider').hidden = open.side && innerWidth > WIDE.side;
  $('used').setAttribute('aria-pressed', open.engine);
  keep();
  if (open.engine) requestAnimationFrame(chart);
}
function look(turn) {
  const system = matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  if (turn) settings.look = (settings.look || system) === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.look = settings.look || system;
  app?.postMessage(settings.look || 'system');
  keep();
  chart();
}

// ------------------------------------------------------------------------------------------------------------ the engine
const rates = [], heat = {last: null, now: null};
let mark = null, watts = 0;
async function poll() {
  clearTimeout(poll.timer);
  if (!document.hidden) try {
    const old = engine, e = await (await call('/engine')).json();
    engine = e;
    if (e.model) {
      const time = performance.now(), w = e.work, same = mark && w.tokens >= mark.tokens;
      if (!same || time - mark.time > 100) { // two answers at almost the same time say nothing about the speed
        if (same) {
          const speed = (w.tokens - mark.tokens) / (time - mark.time) * 1000;
          if (e.sessions.active || speed || rates.at(-1)) rates.push(speed);
          if (rates.length > 80) rates.shift();
          watts = (w.millijoules - mark.energy) / (time - mark.time);
          if (w.experts > mark.experts) heat.hits = 1 - (w.experts_read - mark.read) / (w.experts - mark.experts);
        }
        mark = {time, tokens: w.tokens, experts: w.experts, read: w.experts_read, energy: w.millijoules};
      }
      if (e.model.experts && open.engine) {
        const map = new Uint8Array(await (await call('/engine/experts')).arrayBuffer());
        if (heat.map?.length !== map.length) heat.warm = new Float32Array(map.length);
        else for (let i = 0; i < map.length; i++) heat.warm[i] = (map[i] ^ heat.map[i]) & 127 ? 1 : heat.warm[i] * .55;
        heat.map = map;
      }
    } else mark = null;
    panel(!old || old.model?.file !== e.model?.file || old.settings.memory !== e.settings.memory || old.settings.skip !== e.settings.skip || old.settings.prefer !== e.settings.prefer || old.settings.local !== e.settings.local || old.settings.power !== e.settings.power || old.opening !== e.opening);
    if (!old && !e.fixed && e.settings.power && settings.power && settings.power !== e.settings.power) power(settings.power); // as last time
    if (!old || old.model?.file !== e.model?.file || old.opening !== e.opening) {
      if (e.model) settings.model = e.model.file;
      keep();
      if (view === 'models' || !path(talk).length) draw();
      restock();
    }
  } catch {
    if (engine) {
      engine = mark = null;
      panel(true);
    }
  }
  poll.timer = setTimeout(poll, live.size || engine?.opening || engine?.sessions?.active ? 500 : 2500);
}
document.onvisibilitychange = () => document.hidden || poll();

const colour = name => {
  const c = getComputedStyle(document.documentElement).getPropertyValue('--' + name).trim();
  return [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
};
function chart() { // the map of the experts, and the speed
  const m = engine?.model, map = $('map'), rate = $('rate');
  if (!m || !map) return;
  if (m.experts && heat.map?.length === m.layers * m.experts && map.clientWidth) {
    const s = Math.max(1, Math.floor(map.clientWidth * devicePixelRatio / m.experts)), gap = s > 3 ? 1 : 0, high = Math.round(1.5 * s);
    if (map.width !== m.experts * s || map.height !== m.layers * high) (map.width = m.experts * s, map.height = m.layers * high);
    const c = map.getContext('2d'), image = c.createImageData(map.width, map.height), [off, on, hot] = ['cell', 'lit', 'hot'].map(colour);
    for (let l = 0, i = 0; l < m.layers; l++)
      for (let e = 0; e < m.experts; e++, i++) {
        const base = heat.map[i] & 128 ? on : off, w = heat.warm[i];
        for (let y = 0; y < high - gap; y++)
          for (let x = 0; x < s - gap; x++) {
            const p = 4 * ((l * high + y) * map.width + e * s + x);
            for (let k = 0; k < 3; k++) image.data[p + k] = base[k] + (hot[k] - base[k]) * w;
            image.data[p + 3] = 255;
          }
      }
    c.putImageData(image, 0, 0);
  }
  const W = rate.width = rate.clientWidth * devicePixelRatio, H = rate.height = rate.clientHeight * devicePixelRatio, c = rate.getContext('2d'), top = Math.max(1, ...rates) * 1.1;
  c.fillStyle = `rgb(${colour('lit')})`;
  const step = W / 80;
  rates.forEach((v, i) => c.fillRect(i * step, H - Math.max(v ? 2 : 0, v / top * H), step - devicePixelRatio, H));
}

const vast = m => m.kind !== 'exact' && m.kind !== 'compact'; // without a limit it gets half of the memory
function panel(all) {
  const e = engine, m = e?.model, box = $('engine');
  $('name').textContent = m ? title(m.file) : e?.opening ? t('opening') + '…' : e ? t('menu') : t('offline');
  $('used').lastChild.textContent = m ? bytes(taken(e)) : t('motor');
  if (all) {
    box.replaceChildren(h('header', {}, h('span', {class: 'grow'}, t('motor')), tool('close', t('close'), flip('engine'))));
    $('version').textContent = e?.version || '';
    if (m) {
      const most = e.computer.memory, least = Math.max(1e6, e.settings.least), scale = Math.log(most / least), value = e.settings.memory && !e.settings.automatic ? e.settings.memory : 0;
      const slider = h('input', {type: 'range', min: 0, max: 200, step: 1, 'aria-label': t('limit'), id: 'limit'});
      const size = () => +slider.value === 200 && !vast(m) ? 0 : Math.ceil(least * Math.exp(scale * slider.value / 200) / 1e6) * 1e6;
      const wanted = x => x ? bytes(x) : t(vast(m) ? 'automatic' : 'nolimit');
      slider.value = e.settings.memory ? Math.log(e.settings.memory / least) / scale * 200 : 200;
      slider.oninput = () => $('wanted').textContent = wanted(size());
      slider.onchange = () => change({memory: size()});
      const cut = h('input', {type: 'range', min: 0, max: 5, step: 1, 'aria-label': t('trade'), id: 'cut'}), by = e.settings.gpu ? 'skip' : 'prefer', low = m.share || 0,
        steps = [0, 1, 2, 3, 4, 5].map(i => by === 'prefer' ? 3 * i / 10 : Math.round((low + (.12 - low) * i / 5) * 1000) / 1000);
      cut.value = steps.reduce((best, x, i) => Math.abs(x - e.settings[by]) < Math.abs(steps[best] - e.settings[by]) ? i : best, 0);
      cut.onchange = () => change({[by]: +cut.value ? steps[cut.value] : 0});
      const place = location.origin + '/v1', copier = tool('copy', t('copy'), () => copy(place, copier));
      const n = m.note || {}, fact = (k, v) => v && [h('dt', {}, k), h('dd', {}, v)], longest = e.settings.context;
      const length = h('select', {'aria-label': t('context'), id: 'longest'}, ...[...new Set([10, 11, 12, 13, 14, 15, 16, 17].map(i => 2 ** i).filter(x => x < e.settings.longest).concat(e.settings.longest, longest))]
        .sort((a, b) => a - b).map(x => h('option', {value: x}, number(x))));
      length.value = longest;
      length.onchange = () => change({context: +length.value});
      box.append(...[
        h('section', {}, h('h3', {}, t('memory')), h('div', {class: 'big'}, h('span', {id: 'process'}), ' ', h('small', {}, value || e.settings.memory ? t('of', bytes(e.settings.memory)) : '')),
          h('div', {class: 'bar'}, h('i', {id: 'part'}), h('u', {id: 'edge', hidden: !e.settings.memory})), mapped(e) && h('p', {class: 'small'}, t('cached', bytes(mapped(e)))),
          !e.fixed && [h('h3', {}, t('limit'), h('span', {class: 'num', id: 'wanted'}, wanted(value))), slider,
            h('div', {class: 'ends'}, h('span', {}, t('least', bytes(least))), value && vast(m) ? h('button', {type: 'button', class: 'link', id: 'auto', onclick: () => change({memory: 0})}, t('automatic')) : '',
              h('span', {}, vast(m) ? bytes(most) : t('nolimit')))]),
        e.settings.power && h('section', {}, h('h3', {}, t('power'), h('span', {class: 'num', id: 'watts'})),
          !e.fixed && h('div', {class: 'pick', id: 'power', role: 'radiogroup', 'aria-label': t('power')}, ...[['auto', 'automatic'], ['cool', 'cool'], ['full', 'whole']].map(([mode, name]) =>
            h('button', {type: 'button', role: 'radio', 'aria-checked': String(e.settings.power === mode), onclick: () => power(mode)}, t(name)))),
          h('p', {class: 'small'}, t(e.settings.power + 'hint'))),
        m.experts && h('section', {}, h('h3', {}, t('experts'), h('span', {class: 'num', id: 'share'})), h('canvas', {id: 'map', role: 'img', 'aria-label': t('maphint')}), h('p', {class: 'small', id: 'about'}, t('maphint')),
          !e.fixed && [h('h3', {}, t('trade')), cut, h('div', {class: 'ends'}, h('span', {}, t('precise')), h('span', {}, t('fast'))), by === 'prefer' && h('p', {class: 'small'}, t('tradehint')),
            e.here && [h('label', {class: 'check'}, h('input', {type: 'checkbox', id: 'local', checked: e.settings.local, onchange: x => change({local: x.target.checked})}), t('local')), h('p', {class: 'small'}, t('localhint', bytes(e.here), bytes(m.bytes)))]]),
        h('section', {}, h('h3', {}, t('rate'), h('span', {class: 'num', id: 'speed'})), h('canvas', {id: 'rate'}), h('dl', {class: 'facts', id: 'facts'})),
        h('section', {}, h('h3', {}, t('model')), h('dl', {class: 'facts'}, fact(t('parameters'), amount(m.weights)), fact(t('file'), bytes(m.bytes)), fact(t('context'), e.fixed ? number(longest) : length),
          fact(t('threads'), e.settings.threads), fact(t('kernels'), e.settings.kernels), fact(t('licence'), n.license), fact(t('origin'), n.origin && link(n.origin, n.origin.split('/').slice(-1)[0]))),
          e.settings.longest < m.positions && h('p', {class: 'small'}, t('fits', number(e.settings.longest))), e.fixed && h('p', {class: 'small'}, t('fixed'))),
        h('section', {}, h('h3', {}, t('others')), h('p', {class: 'small'}, t('othershint')), h('div', {class: 'address'}, h('code', {}, place), copier)),
      ].filter(Boolean));
      if (m.experts) {
        const map = $('map');
        map.onmousemove = x => {
          const b = map.getBoundingClientRect(), l = Math.floor((x.clientY - b.top) / b.height * m.layers), k = Math.floor((x.clientX - b.left) / b.width * m.experts);
          $('about').textContent = t('cell', l + 1, k + 1, t(heat.map?.[l * m.experts + k] & 128 ? 'here' : 'away'));
        };
        map.onmouseleave = () => $('about').textContent = t('maphint');
      }
    } else box.append(h('section', {class: 'small'}, e?.opening ? t('opening') + '…' : e ? t('none') : t('offline')));
    buttons();
  }
  if (!m) return;
  const now = taken(e), top = e.settings.memory || now, whole = Math.max(top, vast(m) ? e.computer.memory / 2 : 0), w = e.work, active = live.size || e.sessions.active, facts = [];
  $('process').textContent = bytes(now);
  $('part').style.width = Math.min(100, now / whole * 100) + '%';
  $('edge').style.left = top / whole * 100 + '%';
  for (const id of ['limit', 'cut', 'auto']) if ($(id)) ($(id).disabled = !!active, $(id).title = active ? t('busy') : '');
  if ($('watts')) $('watts').textContent = [e.settings.power === 'auto' && e.settings.cool && t('cooling'), active && watts && number(watts, watts < 10 ? 1 : 0) + ' W'].filter(Boolean).join(' · ');
  $('speed').textContent = rates.length ? number(rates.slice(-3).reduce((a, b) => a + b, 0) / Math.min(3, rates.length), 1) : '';
  if (m.experts && heat.map) $('share').textContent = number(100 * heat.map.reduce((n, x) => n + (x >> 7), 0) / heat.map.length) + '%';
  if (heat.hits != null && m.experts) facts.push([t('hits'), number(100 * heat.hits, 1) + '%']);
  if (w.bytes_read) facts.push([t('read'), bytes(w.bytes_read)]);
  if (w.guessed) facts.push([t('guesses'), number(100 * w.right / w.guessed) + '%']);
  facts.push([t('kept'), bytes(e.memory.conversations)]);
  if (e.memory.conversations_on_disk) facts.push([t('filed'), bytes(e.memory.conversations_on_disk)]);
  if (e.memory.returned) facts.push([t('returned'), bytes(e.memory.returned)]);
  if (e.memory.gpu) facts.push(['GPU', bytes(e.memory.gpu)]);
  compare($('start'));
  $('facts').replaceChildren(...facts.flatMap(([k, v]) => [h('dt', {}, k), h('dd', {}, v)]));
  meter();
  chart();
}

async function power(mode) { // the model stays open
  settings.power = mode;
  keep();
  try {
    await call('/engine', {power: mode});
  } catch (e) {
    show(t('failed'), h('div', {class: 'in'}, h('p', {class: 'problem'}, reason(e))));
  }
  poll();
}

async function change(what, where = '/engine') { // other settings: the engine opens the model again
  pressing?.stop.abort();
  early?.stop.abort();
  early = null;
  engine = {...engine, opening: true, model: null};
  mark = null;
  rates.length = 0;
  heat.map = heat.hits = null;
  panel(true);
  draw();
  try {
    await call(where, what);
  } catch (e) {
    show(t('failed'), h('div', {class: 'in'}, h('p', {class: 'problem'}, reason(e))));
  }
  poll();
}

// --------------------------------------------------------------------------------------------------------- the question
function size() {
  const x = $('text');
  x.style.height = 'auto';
  x.style.height = x.scrollHeight + 'px';
}
const pages = f => [f.pages > 1 && t('pages', number(f.pages)), f.text && t('about', number(tokens(f.text)))].filter(Boolean).join(' · ');
const face = f => f.thumb ? h('img', {src: f.thumb, alt: ''}) : icon(f.picture ? 'image' : 'file');
const chip = f => h('button', {type: 'button', class: 'file', title: t('sees'), onclick: () => peek(f)}, face(f), h('span', {class: 'grow'}, h('b', {}, f.name), h('span', {class: 'small num'}, pages(f))));
const given = parts => { // which passages of long files went with a question
  const all = parts.reduce((n, p) => n + p.keys.length, 0), much = all === 1 ? t('gaveone') : t('gave', number(all));
  const where = [...new Set(parts.flatMap(p => p.where.map(x => +x.match(/\d+$/)?.[0])))].filter(Boolean).sort((a, b) => a - b), runs = [];
  for (const n of where) runs.at(-1)?.[1] === n - 1 ? runs.at(-1)[1] = n : runs.push([n, n]);
  return h('button', {type: 'button', class: 'link small given', onclick: () => show(much, h('div', {class: 'in'}, h('p', {class: 'small'}, t('gavehint')),
    parts.map(p => [parts.length > 1 && h('h3', {}, p.name), h('pre', {}, p.text)])), true)}, [much,
    runs.length && t('onpages', runs.slice(0, 8).map(([a, b]) => a === b ? a : a + '–' + b).join(', ') + (runs.length > 8 ? '…' : ''))].filter(Boolean).join(' · '));
};
const peek = f => show(f.name, h('div', {class: 'in'}, h('p', {class: 'small'}, f.picture ? t('seen') : t('sees')), h('pre', {}, f.text)), true);
const told = f => f.error || (!f.ready ? f.pages ? t('page', number(f.page), number(f.pages)) : t('scanning') + '…' : [pages(f), early?.files.includes(f) && (early.read ? t('known') : !early.over && early.progress &&
  t('ahead', number(early.progress.done / early.progress.total * 100)))].filter(Boolean).join(' · '));
const tell = () => files.forEach((f, i) => $('chosen').children[i] && ($('chosen').children[i].querySelector('.num').textContent = told(f)));
function chosen() {
  $('chosen').replaceChildren(...files.map(f => h('div', {class: 'file' + (f.error ? ' bad' : '')}, face(f), h('span', {class: 'grow'}, h('b', {title: f.name}, f.name),
    h('span', {class: 'small num'}, told(f)), !f.ready && h('div', {class: 'track' + (f.pages ? '' : ' busy')}, h('i', {style: false}))),
  tool('close', t('remove'), () => {
    f.stop.abort();
    files = files.filter(x => x !== f);
    foresee();
    chosen();
    buttons();
  }))));
  files.forEach((f, i) => f.pages && !f.ready && ($('chosen').children[i].querySelector('.track i').style.width = f.page / f.pages * 100 + '%'));
}
const small = async file => { // a picture of the picture
  const b = await createImageBitmap(file), s = Math.min(1, 160 / Math.min(b.width, b.height)), c = h('canvas', {width: Math.round(b.width * s), height: Math.round(b.height * s)});
  c.getContext('2d').drawImage(b, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', .7);
};
// Office files are zip archives with XML inside. Their text comes out here, so it needs nothing else on any computer.
async function archive(file) {
  const raw = new Uint8Array(await file.arrayBuffer()), v = new DataView(raw.buffer), two = i => v.getUint16(i, true), four = i => v.getUint32(i, true), parts = new Map();
  let end = raw.length - 22, room = 2e8; // bytes of XML, against files that pretend to be small
  while (four(end) !== 0x06054b50) end--;
  for (let n = two(end + 10), p = four(end + 16); n--; p += 46 + two(p + 28) + two(p + 30) + two(p + 32)) parts.set(new TextDecoder().decode(raw.subarray(p + 46, p + 46 + two(p + 28))), p);
  return async name => {
    const p = parts.get(name), out = [];
    if (p === undefined) return null;
    const at = four(p + 42), from = at + 30 + two(at + 26) + two(at + 28);
    let s = new Blob([raw.subarray(from, from + four(p + 20))]).stream();
    if (two(p + 10)) s = s.pipeThrough(new DecompressionStream('deflate-raw'));
    for (const r = s.getReader(); ;) {
      const {done, value} = await r.read();
      if (done) break;
      if ((room -= value.length) < 0) throw new Error(t('broken'));
      out.push(value);
    }
    return new DOMParser().parseFromString(await new Blob(out).text(), 'text/xml').documentElement;
  };
}
const every = (x, name) => x ? [...x.getElementsByTagNameNS('*', name)] : [];
const attribute = (x, name) => [...x?.attributes || []].find(a => a.localName === name)?.value;
const SILENT = new Set(['del', 'moveFrom', 'instrText', 'delText', 'Fallback', 'tracked-changes', 'annotation', 'pPr', 'rPr', 'notes', 'forms']);
const columns = x => [...x.children].filter(c => /^(tc|table-cell)$/.test(c.localName)).flatMap(c => Array(Math.min(+attribute(c, 'number-columns-repeated') || 1, 64)).fill(written(c).trim().replace(/\n+/g, ' ')));
function written(x) { // the text of a part of a document, with # for headings and - for lists
  let s = '';
  for (const c of x.childNodes) {
    const n = c.localName, open = c.namespaceURI?.includes('opendocument');
    if (!n) s += c.nodeType === 3 && x.namespaceURI?.endsWith(':text:1.0') ? c.data.replace(/\s+/g, ' ') : '';
    else if (n === 't') s += c.textContent;
    else if (n === 'tab') s += '\t';
    else if (n === 'br' || n === 'cr' || n === 'line-break') s += '\n';
    else if (n === 's' && open) s += ' '.repeat(+attribute(c, 'c') || 1);
    else if (n === 'tr' || n === 'table-row') s += columns(c).join(' | ').replace(/[ |]+$/, '') + '\n';
    else if (n === 'p' || n === 'h') {
      const style = [...c.children].find(e => e.localName === 'pPr'), head = n === 'h' ? +attribute(c, 'outline-level') || 1 : +/^(?:Heading|Titolo|Titre|Ttulo|berschrift)(\d)/i.exec(attribute(every(style, 'pStyle')[0], 'val') || '')?.[1];
      s += (head ? '#'.repeat(head) + ' ' : every(style, 'numPr').length ? '- ' : '') + written(c) + '\n';
    } else if (!SILENT.has(n)) s += written(c);
  }
  return s;
}
async function office(file) { // [title, text] of every sheet, slide or document
  const get = await archive(file), content = await get('content.xml');
  if (content) { // LibreOffice
    const body = every(content, 'body')[0].firstElementChild, tables = body.localName === 'spreadsheet';
    if (!tables && body.localName !== 'presentation') return [['', written(body)]];
    return [...body.children].filter(x => x.localName === (tables ? 'table' : 'page')).map((x, i) => [tables ? 'sheet ' + attribute(x, 'name') : 'page ' + (i + 1), written(x)]);
  }
  const word = await get('word/document.xml');
  if (word) return [['', written(word)]];
  const book = await get('xl/workbook.xml'), folder = book ? 'xl/' : 'ppt/', links = new Map(every(await get(`${folder}_rels/${book ? 'workbook' : 'presentation'}.xml.rels`), 'Relationship').map(r => {
    const to = attribute(r, 'Target');
    return [attribute(r, 'Id'), to[0] === '/' ? to.slice(1) : folder + to];
  })), linked = x => get(links.get([...x.attributes].find(a => a.localName === 'id' && a.prefix).value)), out = [];
  if (!book) {
    for (const s of every(await get('ppt/presentation.xml'), 'sldId')) out.push(['page ' + (out.length + 1), written(await linked(s))]);
    return out;
  }
  const words = every(await get('xl/sharedStrings.xml'), 'si').map(s => every(s, 't').filter(x => x.parentNode.localName !== 'rPh').map(x => x.textContent).join('')), styles = await get('xl/styles.xml');
  const own = new Map(every(styles, 'numFmt').map(x => [attribute(x, 'numFmtId'), attribute(x, 'formatCode').replace(/"[^"]*"|\[[^\]]*\]|\\./g, '')]));
  const dates = [...every(styles, 'cellXfs')[0]?.children || []].map(x => {
    const n = attribute(x, 'numFmtId');
    return n >= 14 && n <= 22 || /[dy]/i.test(own.get(n) || '');
  });
  const value = c => {
    const kind = attribute(c, 't') || 'n', v = every(c, 'v')[0]?.textContent ?? '';
    if (kind === 's') return words[v] ?? '';
    if (kind === 'inlineStr') return every(c, 't').map(x => x.textContent).join('');
    if (kind === 'b') return v === '1' ? 'TRUE' : 'FALSE';
    if (kind !== 'n' || v === '') return v;
    return dates[attribute(c, 's') || 0] ? new Date(Math.round((v - 25569) * 1440) * 6e4).toISOString().slice(0, 16).replace('T', ' ').replace(' 00:00', '') : String(+(+v).toPrecision(12));
  };
  for (const s of every(book, 'sheet')) out.push(['sheet ' + attribute(s, 'name'), every(await linked(s), 'row').map(r => {
    const line = [];
    for (const c of r.children) line[attribute(c, 'r') ? [...attribute(c, 'r').replace(/\d+/, '')].reduce((n, x) => n * 26 + x.charCodeAt(0) - 64, 0) - 1 : line.length] = value(c).replace(/\s+/g, ' ');
    return Array.from(line, x => x ?? '').join('\t');
  }).join('\n')]);
  return out;
}

const READER = {it: {'the file is empty': 'il file è vuoto', 'the file cannot be read': 'non riesco a leggere questo file', 'this file cannot be read': 'non riesco a leggere questo file', 'this picture cannot be read': 'non riesco a leggere questa immagine', 'this PDF asks for a password': 'questo PDF chiede una password',
  'this PDF is damaged': 'questo PDF è danneggiato', 'this PDF has no pages': 'questo PDF non ha pagine', 'this document cannot be opened': 'non riesco ad aprire questo documento'}}; // what zerodram-reader may answer
async function read(file, f) {
  if (f.picture) f.thumb = await small(file).catch(() => '');
  const finish = all => {
    f.pages = all.length;
    f.text = all.map(([title, x]) => (all.length > 1 ? `[${title}]\n` : '') + x.replace(/[ \t]+$/gm, '').replace(/\n{3,}/g, '\n\n').trim()).join('\n\n');
    if (!all.some(([, x]) => x.trim())) throw new Error(t('nothing'));
  };
  if (/\.(doc|xls|ppt)[xm]$|\.od[tsp]$/i.test(file.name) && window.DecompressionStream) return finish(await office(file).catch(() => {
    throw new Error(t('broken'));
  }));
  if (!f.picture && !/\.(pdf|docx?|odt|rtf)$/i.test(file.name) && file.size < 2e7) {
    const raw = await file.arrayBuffer();
    for (const kind of ['utf-8', 'utf-16', 'windows-1252']) try {
      const text = new TextDecoder(kind, {fatal: true}).decode(raw);
      if (!/[\0-\x08\x0e-\x1a]/.test(text) && !(kind === 'utf-16' && /[\ue000-\uf8ff\ufffe]/.test(text))) return void (f.text = text.trim());
    } catch {}
  }
  if (!engine?.reader) throw new Error(t('noreader', file.name));
  const r = await call('/read', file, f.stop.signal), from = r.body.pipeThrough(new TextDecoderStream()).getReader(), all = [];
  for (let rest = ''; ;) {
    const {done, value} = await from.read();
    if (done) break;
    rest += value;
    for (let i; (i = rest.indexOf('\n')) >= 0; rest = rest.slice(i + 1)) {
      const p = JSON.parse(rest.slice(0, i));
      if (p.error) throw new Error(READER[LANG]?.[p.error] || p.error);
      all.push(['page ' + p.page, p.text]);
      [f.page, f.pages] = [p.page, p.pages];
      chosen();
    }
  }
  finish(all);
}
function take(from) {
  if (shopping()) view = 'talk', draw();
  for (const file of from) {
    const f = {name: file.name, text: '', picture: /^image\/(?!svg)/.test(file.type) || /\.(heic|heif|tiff?)$/i.test(file.name), stop: new AbortController()};
    files = [...files, f];
    read(file, f).catch(e => f.error = reason(e)).finally(() => {
      f.ready = true;
      foresee();
      chosen();
      buttons();
    });
  }
  chosen();
  buttons();
  $('text').focus();
}
const headline = s => {
  s = s.replace(/\s+/g, ' ').trim();
  return s.length > 60 ? s.slice(0, 60).replace(/\s\S*$/, '') + '…' : s;
};
const ready = () => engine?.model && files.every(f => f.ready) && ($('text').value.trim() || files.some(f => f.text));
function buttons() {
  const busy = talk && writing(talk).length && !ready(), go = $('go'), own = files.filter(f => f.text), long = !!engine?.model && !!talk && late(talk, talk.at, own);
  go.replaceChildren(icon(busy ? 'stop' : 'up'));
  go.title = go.ariaLabel = t(busy ? 'stop' : talk && writing(talk).length ? 'line' : 'send');
  go.disabled = !busy && !ready();
  $('hint').textContent = long ? t('lengthy', number(own.reduce((n, f) => n + tokens(f.text), 0))) : t('hint');
  const choice = engine?.model?.thoughts === 'choice', thinks = settings.think || !choice; // some always do
  $('think').hidden = !choice && engine?.model?.thoughts !== 'own';
  $('think').setAttribute('aria-pressed', thinks);
  $('think').lastChild.textContent = t(!thinks ? 'think' : settings.deep ? 'deeply' : 'briefly');
  $('count').lastChild.textContent = '×' + settings.count;
  $('count').hidden = settings.count < 2;
  $('ghost').setAttribute('aria-pressed', !!talk?.temporary);
  meter();
}
const ring = () => {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('viewBox', '0 0 20 20');
  s.setAttribute('class', 'ring');
  s.setAttribute('aria-hidden', 'true');
  for (let i = 0; i < 2; i++) {
    const c = document.createElementNS(s.namespaceURI, 'circle');
    for (const [k, v] of Object.entries({cx: 10, cy: 10, r: 8, pathLength: 100, 'stroke-dasharray': i ? '0 100' : '100 0'})) c.setAttribute(k, v);
    s.append(c);
  }
  return s;
};
function shares(x) { // what takes how much room: the tokens that the model has read when the next question comes
  const {brief, way} = rest(x, x.at), sum = f => way.reduce((n, o) => n + (f(o) || 0), 0), now = way.findLast(o => live.has(o));
  const out = {rules: tokens(settings.system), brief: brief ? tokens(brief.text) : 0, papers: sum(o => tokens(filed(o))), yours: sum(o => o.role === 'user' && tokens(o.text)),
    theirs: sum(o => o.role !== 'user' && tokens(o.text)), thoughts: now ? tokens(now.thoughts || '') : 0};
  const known = Object.values(out).reduce((a, b) => a + b), marks = way.length * FRAME + (brief ? tokens(BEFORE) + 3 * FRAME : 0);
  out.rules += counted.mark === sign(x) ? Math.max(0, counted.total - known) : marks; // the marks between the messages, too
  return out;
}
function meter() { // how much of the longest conversation is used
  const all = engine?.settings?.context, room = $('room');
  room.hidden = !engine?.model || !talk || !path(talk).length;
  if (room.hidden) return;
  const parts = shares(talk), used = Object.values(parts).reduce((a, b) => a + b), share = Math.min(100, used / all * 100);
  room.querySelector('circle + circle').setAttribute('stroke-dasharray', `${Math.max(2, share)} 100`);
  room.lastChild.textContent = number(share) + '%';
  room.title = `${t('space')}: ${number(used)} / ${number(all)}`;
  room.classList.toggle('works', pressing?.talk === talk);
  const box = document.querySelector('.space');
  if (box) box.replaceWith(space());
  const mark = sign(talk);
  if (counted.mark !== mark && meter.asked !== mark && !writing(talk).length) {
    meter.asked = mark;
    count(talk).then(meter).catch(() => {});
  }
}
function space() { // the panel behind the ring
  const all = engine.settings.context, parts = shares(talk), used = Object.values(parts).reduce((a, b) => a + b), percent = n => n / all * 100, busy = !!live.size || !!pressing;
  const row = (kind, n) => [h('dt', {}, h('i', {class: kind}), t(kind)), h('dd', {}, number(n)), h('dd', {}, number(percent(n), percent(n) < 10 && n ? 1 : 0) + '%')];
  const fill = Object.entries(parts).filter(([, n]) => n).map(([k, n]) => {
    const x = h('i', {class: k, title: `${t(k)}: ${number(n)}`});
    x.style.width = percent(n) + '%';
    return x;
  }), edge = h('i', {class: 'edge', title: t('selfpress')});
  edge.style.left = settings.press * 100 + '%';
  const when = h('select', {'aria-label': t('selfpress'), onchange: () => {
    settings.press = +when.value;
    keep();
    meter();
  }}, ...[.3, .5, .7, .85, 0].map(x => h('option', {value: x}, x ? t('at', number(x * 100)) : t('never'))));
  when.value = settings.press;
  return h('div', {class: 'space'}, h('header', {}, h('b', {}, t('space')), h('span', {class: 'small num'}, t('tokens', `${number(used)} / ${number(all)}`))), h('div', {class: 'stack'}, ...fill, settings.press > 0 && edge),
    h('dl', {}, ...Object.entries(parts).filter(([k, n]) => n || k !== 'thoughts').flatMap(([k, n]) => row(k, n)), ...row('free', Math.max(0, all - used))), h('p', {class: 'small'}, t('loose')),
    h('label', {}, h('span', {}, t('selfpress')), when), h('button', {type: 'button', class: 'main', disabled: busy || !pressable(talk), onclick: () => {
      delete talk.unpressed;
      down = true;
      press(talk);
      follow();
    }}, pressing ? t('pressing') + '…' : t('press')), !pressing && !pressable(talk) && h('p', {class: 'small'}, t('shortly')));
}
function options() {
  const range = (name, label, min, max, step) => {
    const out = h('span', {class: 'num'}, number(settings[name], 2)), field = h('input', {type: 'range', min, max, step, name});
    field.value = settings[name];
    field.oninput = () => out.textContent = number(+field.value, 2);
    return h('label', {}, h('span', {}, label, out), field);
  };
  const field = (name, label, more) => {
    const x = h('input', {type: 'number', name, ...more});
    x.value = settings[name] || (name === 'max_tokens' ? '' : settings[name]);
    return h('label', {}, h('span', {}, label), x);
  };
  const system = h('textarea', {name: 'system'});
  system.value = settings.system;
  show(t('settings'), h('form', {class: 'in', onsubmit: e => {
    e.preventDefault();
    const f = e.target.elements;
    Object.assign(settings, {system: f.system.value, temperature: +f.temperature.value, top_p: +f.top_p.value, top_k: Math.max(1, +f.top_k.value || 40), max_tokens: Math.max(0, +f.max_tokens.value || 0), emoji: f.emoji.checked, seed: f.seed.value === '' ? '' : +f.seed.value, count: Math.min(4, Math.max(1, +f.count.value || 1))});
    keep();
    $('box').close();
    buttons();
  }}, h('label', {}, h('span', {}, t('system')), system), h('div', {class: 'pair'}, range('temperature', t('temperature'), 0, 2, .05), range('top_p', t('nucleus'), .05, 1, .05),
    field('top_k', t('candidates'), {min: 1, max: 1000}), field('max_tokens', t('length'), {min: 1, max: 1048576}), field('count', t('variants'), {min: 1, max: 4}), field('seed', t('seed'), {min: 0, max: 4294967295})), h('label', {class: 'check'}, h('input', {type: 'checkbox', name: 'emoji', checked: settings.emoji}), t('emoji')), h('button', {class: 'main'}, t('save'))));
}

// --------------------------------------------------------------------------------------------------------------- start
const spin = () => h('span', {class: 'spin', 'aria-hidden': 'true'}, Array.from({length: 9}, () => h('i')));
const logo = () => {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('viewBox', '0 0 12 12');
  s.setAttribute('class', 'logo');
  s.setAttribute('aria-hidden', 'true');
  for (let i = 0; i < 9; i++) {
    const r = document.createElementNS(s.namespaceURI, 'rect');
    for (const [k, v] of Object.entries({x: i % 3 * 4 + .3, y: Math.floor(i / 3) * 4 + .3, width: 3.4, height: 3.4, rx: .8, fill: [0, 2, 4, 6].includes(i) ? 'var(--lit)' : 'var(--cell)'})) r.setAttribute(k, v);
    s.append(r);
  }
  return s;
};
if (app) {
  document.documentElement.classList.add('app');
  addEventListener('mousedown', e => {
    if (!e.button && e.target.closest('#bar, #side > header') && !e.target.closest('button')) app.postMessage(e.detail > 1 ? 'zoom' : 'drag');
  });
}
const flip = name => () => layout({[name]: !open[name]});
$('side').setAttribute('aria-label', t('chats'));
$('side').append(h('header', {}, logo(), h('b', {class: 'grow'}, 'ZeroDRAM'), tool('menu', t('side'), flip('side'))),
  h('button', {id: 'new', type: 'button', class: 'entry', onclick: () => select(fresh())}, icon('add'), t('new')), h('button', {id: 'shop', type: 'button', class: 'entry', onclick: () => go('models')}, icon('shelf'), t('models'), h('span', {id: 'loading', class: 'num'})), h('input', {id: 'find', type: 'search', placeholder: t('find'), 'aria-label': t('find'), oninput: list}), h('div', {id: 'talks'}),
  h('footer', {}, tool('sun', t('look'), () => look(true)), tool('bin', t('wipe'), () => show(t('wipe'), h('div', {class: 'in'}, h('p', {}, t('sure')), h('button', {type: 'button', class: 'main', onclick: () => {
    if (store) shelf().clear();
    talks.forEach(x => x.temporary = true);
    talks.clear();
    $('box').close();
    select(fresh());
  }}, t('wipe'))))), h('span', {class: 'grow'}), h('a', {class: 'small num', id: 'version', title: t('news'), target: '_blank', rel: 'noopener', href: 'https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases'})));
$('bar').append(tool('menu', t('side'), flip('side'), {id: 'sider'}), h('span', {id: 'title', class: 'grow'}), tool('ghost', t('temporary'), () => select(fresh(!talk.temporary)), {id: 'ghost'}),
  h('button', {id: 'used', type: 'button', class: 'num', title: t('motor'), onclick: flip('engine')}, icon('chip'), h('span')));
$('ideas').append(...WORDS[LANG].ideas.map(([name, s]) => h('button', {type: 'button', title: s, onclick: () => {
  $('text').value = s;
  size();
  $('text').focus();
  buttons();
}}, name)));
const picker = h('input', {type: 'file', multiple: true, hidden: true, onchange: () => {
  take(picker.files);
  picker.value = '';
}});
$('ask').append(h('div', {id: 'chosen', class: 'files'}), h('textarea', {id: 'text', rows: 1, placeholder: t('write'), 'aria-label': t('write')}), picker, h('div', {class: 'row'}, tool('clip', t('attach'), () => picker.click()), tool('tune', t('settings'), options),
  h('button', {type: 'button', id: 'think', class: 'pill words', title: t('think'), hidden: true, onclick: () => {
    const off = engine?.model?.thoughts === 'choice'; // off, briefly, in depth
    [settings.think, settings.deep] = !settings.think && off ? [true, false] : !settings.deep ? [settings.think, true] : [off ? false : settings.think, false];
    keep();
    buttons();
  }}, icon('mind'), h('span', {}, t('think'))), h('button', {type: 'button', id: 'count', class: 'pill', title: t('variants'), 'aria-label': t('variants'), onclick: () => {
    settings.count = settings.count % 4 + 1;
    keep();
    buttons();
  }}, icon('many'), '×1'), h('span', {class: 'grow'}), h('button', {id: 'room', type: 'button', class: 'pill num', hidden: true, 'aria-label': t('space'), onclick: () => menu($('room'), space())}, ring(), h('span')), h('button', {id: 'model', type: 'button', class: 'pill', title: t('menu'), onclick: choose}, h('span', {id: 'name'}, '…'), icon('down')), h('button', {id: 'go'})));
$('ask').onsubmit = e => {
  e.preventDefault();
  if (ready()) send();
  else stopping();
};
$('text').oninput = () => {
  size();
  buttons();
  clearTimeout(foresee.wait);
  if (/^.?$|[^\p{L}\p{N}]$/u.test($('text').value)) foresee(); // after every word
  else foresee.wait = setTimeout(foresee, 400);
};
$('text').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send();
  } else if (e.key === 'ArrowUp' && !e.target.value) {
    const mine = path(talk).findLast(n => n.role === 'user');
    if (mine) (e.preventDefault(), edit(talk, mine, shown.get(mine).box));
  }
};
$('text').onpaste = e => e.clipboardData.files.length && (e.preventDefault(), take(e.clipboardData.files));
document.ondragover = e => {
  e.preventDefault();
  $('ask').classList.add('drop');
};
document.ondragleave = e => e.relatedTarget || $('ask').classList.remove('drop');
document.ondrop = e => {
  e.preventDefault();
  $('ask').classList.remove('drop');
  take(e.dataTransfer.files);
};
document.onkeydown = e => {
  const command = e.metaKey || e.ctrlKey;
  if (e.key === 'Escape' && !$('box').open && !document.querySelector('.editing')) stopping();
  else if (command && e.key === 'k') (e.preventDefault(), layout({side: true}), $('find').focus());
  else if (command && e.shiftKey && e.key.toLowerCase() === 'o') (e.preventDefault(), select(fresh()));
};
$('veil').onclick = () => layout(innerWidth > WIDE.side ? {engine: false} : {side: false, engine: false});
matchMedia('(prefers-color-scheme: dark)').onchange = () => look();
let width = innerWidth;
addEventListener('resize', () => {
  const change = {};
  for (const k in WIDE) if (innerWidth > WIDE[k] !== width > WIDE[k]) change[k] = innerWidth > WIDE[k] && settings[k === 'engine' ? 'panel' : k];
  width = innerWidth;
  layout(change);
});
talk = fresh();
look();
layout({side: innerWidth > WIDE.side && settings.side, engine: innerWidth > WIDE.engine && settings.panel});
draw();
poll();
opened.then(() => {
  if (store) store.transaction('talks').objectStore('talks').getAll().onsuccess = e => {
    e.target.result.forEach(x => talks.set(x.id, x));
    list();
  };
});
$('text').focus();
</script>
</body>
</html>
)page"
