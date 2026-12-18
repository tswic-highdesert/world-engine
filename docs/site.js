const captures = [
  ['highlands', 'Rift highlands', 'planet-mountains', 'A river winds between steep, snow-lined cliffs'],
  ['runner-ground', 'Cliff Runner', 'planet-runner-ground', 'The Cliff Runner stands with wings folded on a snowy ledge'],
  ['reef', 'Sunlit reef', 'ocean-reef', 'Fish swim through a stone arch surrounded by coral', 'underwater'],
  ['desert', 'Glass Dune Sea', 'planet-desert', 'The dry continent seen from above'],
  ['jungle', 'Jungle floor', 'jungle-fauna-hero', 'A small reptile rests on a moss-covered log', 'jungle'],
  ['coast', 'Coastal breakers', 'ocean-coast-surf', 'Breaking waves roll over a rocky shore beneath an overcast sky'],
  ['runner', 'Dune flight', 'planet-runner-dunes', 'The Cliff Runner glides just above a dune crest'],
  ['woodland', 'Woodland fungi', 'woodland-floor', 'Mushrooms sprout beside leaf litter on a mossy rock', 'woodland'],
  ['monsoon', 'Monsoon lowlands', 'planet-jungle', 'Wetlands and winding channels beneath the clouds'],
  ['orbit', 'Orbit', 'planet', 'The cloud-covered planet against the stars']
]
const byId = id => document.getElementById(id)
let current = 0
function show(offset) {
  current = (current + offset + captures.length) % captures.length
  const [image, name, shot, alt, pack] = captures[current]
  byId('full').href = byId('shot').src = 'images/' + image + '.jpg'
  byId('shot').alt = alt
  byId('name').textContent = name
  const prepare = pack ? 'python3 scripts/models.py ' + pack + ' && ' : ''
  byId('command').textContent = prepare + './world --shot ' + shot
  byId('number').textContent = (current + 1) + ' / ' + captures.length
}
byId('next').onclick = () => show(1)
byId('prev').onclick = () => show(-1)
show(0)
byId('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(byId('shell').textContent)
    byId('copy').textContent = 'Copied'
  } catch {
    const range = document.createRange()
    range.selectNodeContents(byId('shell'))
    const selection = window.getSelection()
    selection.removeAllRanges()
    selection.addRange(range)
    byId('copy').textContent = 'Selected'
  }
  setTimeout(() => { byId('copy').textContent = 'Copy' }, 2000)
}
const stages = {
  before: 'Intact dam between a dry pit and the river',
  during: 'Water begins to surge through a gap in the dam',
  after: 'Water fills the excavation after the dam breaks'
}
const buttons = document.querySelectorAll('[data-frame]')
for (const button of buttons) {
  button.onclick = () => {
    const stage = button.dataset.frame
    byId('dam').src = 'images/dam-' + stage + '.jpg'
    byId('dam').alt = stages[stage]
    for (const item of buttons) item.setAttribute('aria-pressed', String(item === button))
  }
}
