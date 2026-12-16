import { serve } from './chrome.mjs';

const { url } = await serve({ port: Number(process.env.PORT ?? process.argv[2] ?? 4174) });
console.log(`Gelatin dev server running at ${url}`);
