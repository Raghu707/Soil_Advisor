import { APP_BASE_HREF } from '@angular/common';
import { CommonEngine } from '@angular/ssr';
import express from 'express';
import { request as httpRequest } from 'node:http';
import { request as httpsRequest } from 'node:https';
import { fileURLToPath, URL } from 'node:url';
import { dirname, join, resolve } from 'node:path';
import bootstrap from './src/main.server';

// The Express app is exported so that it can be used by serverless Functions.
export function app(): express.Express {
  const server = express();
  const serverDistFolder = dirname(fileURLToPath(import.meta.url));
  const browserDistFolder = resolve(serverDistFolder, '../browser');
  const indexHtml = join(serverDistFolder, 'index.server.html');

  const commonEngine = new CommonEngine();

  server.set('view engine', 'html');
  server.set('views', browserDistFolder);

  server.all('/api/*', (req, res) => {
    const target = new URL(
      req.originalUrl,
      process.env['AI_SERVICE_URL'] || 'http://127.0.0.1:8000'
    );
    const request = target.protocol === 'https:' ? httpsRequest : httpRequest;
    const proxyRequest = request(
      target,
      {
        method: req.method,
        headers: { ...req.headers, host: target.host }
      },
      (proxyResponse) => {
        res.status(proxyResponse.statusCode || 502);
        for (const [name, value] of Object.entries(proxyResponse.headers)) {
          if (value !== undefined) {
            res.setHeader(name, value);
          }
        }
        proxyResponse.pipe(res);
      }
    );

    proxyRequest.on('error', (error: Error) => {
      console.error('AI service proxy failed:', error.message);
      if (!res.headersSent) {
        res.status(502).json({ detail: 'The SoilAdvisor AI service is unavailable.' });
      }
    });
    res.on('close', () => {
      if (!res.writableEnded) {
        proxyRequest.destroy();
      }
    });
    req.pipe(proxyRequest);
  });

  // Example Express Rest API endpoints
  // server.get('/api/**', (req, res) => { });
  // Serve static files from /browser
  server.get('*.*', express.static(browserDistFolder, {
    maxAge: '1y'
  }));

  // All regular routes use the Angular engine
  server.get('*', (req, res, next) => {
    const { protocol, originalUrl, baseUrl, headers } = req;

    commonEngine
      .render({
        bootstrap,
        documentFilePath: indexHtml,
        url: `${protocol}://${headers.host}${originalUrl}`,
        publicPath: browserDistFolder,
        providers: [{ provide: APP_BASE_HREF, useValue: baseUrl }],
      })
      .then((html) => res.send(html))
      .catch((err) => next(err));
  });

  return server;
}

function run(): void {
  const port = process.env['PORT'] || 4000;

  // Start up the Node server
  const server = app();
  server.listen(port, () => {
    console.log(`Node Express server listening on http://localhost:${port}`);
  });
}

run();
