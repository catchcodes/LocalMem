// Each benchmark group and the case study keep their own selection.
for (const group of document.querySelectorAll('.switch, #trace')) {
  const buttons = group.querySelectorAll('button');
  function select(active) {
    for (const button of buttons) {
      button.setAttribute('aria-pressed', button === active);
      document.getElementById(button.getAttribute('aria-controls')).hidden = button !== active;
    }
  }
  for (const button of buttons) button.onclick = () => select(button);
  select(buttons[0]);
  group.hidden = false;
}

const copy = document.querySelector('#copy');
const code = document.querySelector('code');
copy.hidden = false;
copy.onclick = async () => {
  try {
    await navigator.clipboard.writeText(code.textContent);
    copy.textContent = 'Copied!';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    copy.textContent = 'Text selected';
  }
  setTimeout(() => copy.textContent = 'Copy BibTeX', 2400);
};

for (const strip of document.querySelectorAll('.rank')) {
  for (let i = 1; i <= 50; i++) {
    const tick = document.createElement('i');
    if (i === Number(strip.dataset.rank)) tick.className = 'hit';
    strip.append(tick);
  }
}
for (const entry of document.querySelectorAll('.legend span')) {
  const bar = document.createElement('span');
  bar.style.flex = parseFloat(entry.querySelector('b').textContent);
  bar.style.background = entry.style.getPropertyValue('--c');
  document.querySelector('.distribution').append(bar);
}
