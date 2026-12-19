async page=>{
 const click=name=>page.getByRole("button",{name}).click({timeout:18000})
 const report=[]
 async function check(name,interrupt=false){
   await click(name)
   await page.getByText(/ms to playback/).waitFor({timeout:3500})
   const started=Date.now()
   if(interrupt)await click("Test recorded interruption")
   await page.getByText(interrupt?/Recorded speech detected/:/Your turn/i).waitFor({timeout:interrupt?3500:20000})
   report.push([name,await page.locator("#latency").innerText(),Date.now()-started,await page.locator("#state").innerText(),await page.locator("#text").innerText()])
 }
 await click("New trial")
 await check("Refill apixaban",true)
 await check("1 · Confirm")
 await check("Refill apixaban")
 await check("1 · Confirm",true)
 await check("Replay receipt")
 await check("Check my prescription status")
 return report
}
