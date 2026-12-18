const captures = [
  ['highlands', 'Rift highlands', 'planet-mountains', 'A ribbon of water winds between snow-lined cliffs beneath a low ceiling of cloud'],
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
const notes = {
  highlands: 'The water looks like a runway. Follow it around the bend and see how long you can keep your wings dry.',
  'runner-ground': 'Folded up, those wings clear the ribs by about two millimeters. Yes, there’s a test for that.',
  reef: 'Try threading the stone arch. The fish have a head start.',
  desert: 'Pick a ridge on the horizon. Fly toward it and watch the little ripples in the sand turn into hills.',
  jungle: 'Look along the fallen trunk. The tail gives away the lizard before the rest of it comes into focus.',
  coast: 'Try to land on the last dry rock. Wait for the next breaker before you declare victory.',
  runner: 'Let go of Space and ride the warm air. How many dunes can you clear without another flap?',
  woodland: 'Get down to mushroom height. A fallen branch is a bridge and a patch of moss is a forest.',
  monsoon: 'Those two gaps in the rock are Tide Gate. Pick one and fly through it.',
  orbit: 'Press F1 to come back here. Somewhere under those clouds is the log with the lizard on it.'
}
const byId = id => document.getElementById(id)
let current = 0
function show(offset) {
  current = (current + offset + captures.length) % captures.length
  const [image, name, shot, alt, pack] = captures[current]
  byId('full').href = byId('shot').src = 'images/' + image + '.jpg'
  byId('shot').alt = alt
  byId('name').textContent = name
  byId('note').textContent = notes[image]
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
