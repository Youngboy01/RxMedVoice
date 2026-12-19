async page=>{
await page.evaluate(()=>{
 navigator.mediaDevices.getUserMedia=async()=>{
 const c=new AudioContext(), source=c.createBufferSource()
 source.buffer=await c.decodeAudioData(await (await fetch('/speaker.wav')).arrayBuffer())
 const output=c.createMediaStreamDestination();source.connect(output);source.start(c.currentTime+.15)
 return output.stream
 }
})
const click=name=>page.getByRole("button",{name,exact:true}).click({timeout:14000})
await click("Speak Rx number")
await page.waitForTimeout(3700)
await click("Stop recording")
await page.getByText(/Check the transcription/).waitFor({timeout:4500})
const digits=await page.locator("#digits").inputValue()
if(digits!=="4092")throw Error(digits)
await click("Can I pick up early?")
await click("Use number")
await page.getByText(/You can request/).waitFor({timeout:3000})
return [digits,await page.locator("#text").innerText(),await page.locator("#latency").innerText()]
}
