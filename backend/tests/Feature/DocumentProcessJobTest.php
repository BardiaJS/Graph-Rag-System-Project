<?php

namespace Tests\Feature;

use App\Jobs\Document\DocumentProcessJob;
use App\Models\ChatSession;
use App\Models\Document;
use App\Models\User;
use App\Services\GraphRagClient;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Mockery;
use Tests\TestCase;

class DocumentProcessJobTest extends TestCase
{
    use RefreshDatabase;

    public function test_successfully_queues_document_and_saves_python_job_id(): void
    {
        $user = User::factory()->create();

        $session = ChatSession::create([
            'user_id' => $user->id,
            'title' => 'Processing test',
        ]);

        $document = Document::create([
            'user_id' => $user->id,
            'chat_session_id' => $session->id,
            'name' => 'sample.pdf',
            'file_path' => 'documents/1/sample.pdf',
            'page_count' => 5,
            'processing_status' => 'pending',
            'metadata' => ['source' => 'test'],
        ]);

        $client = Mockery::mock(GraphRagClient::class);

        $client->shouldReceive('processDocument')
            ->once()
            ->with(
                $user->id,
                $session->id,
                'documents/1/sample.pdf',
                [$document->id]
            )
            ->andReturn([
                'status' => 'queued',
                'job_id' => 'doc-test-123',
                'document_id' => $document->id,
            ]);

        $this->app->instance(GraphRagClient::class, $client);

        (new DocumentProcessJob($user, $session, [$document->id]))->handle($client);

        $document->refresh();

        $this->assertSame('processing', $document->processing_status);
        $this->assertNull($document->processing_error);
        $this->assertSame('doc-test-123', $document->metadata['job_id']);
        $this->assertSame('test', $document->metadata['source']);
    }

    public function test_python_error_marks_document_as_failed(): void
    {
        $user = User::factory()->create();
        $session = ChatSession::create([
            'user_id' => $user->id,
            'title' => 'Failure test',
        ]);
        $document = Document::create([
            'user_id' => $user->id,
            'chat_session_id' => $session->id,
            'name' => 'sample.pdf',
            'file_path' => 'documents/1/sample.pdf',
            'page_count' => 5,
            'processing_status' => 'pending',
            'metadata' => [],
        ]);

        $client = Mockery::mock(GraphRagClient::class);
        $client->shouldReceive('processDocument')
            ->once()
            ->andThrow(new \App\Services\GraphRagException('Python unavailable'));

        (new DocumentProcessJob($user, $session, [$document->id]))->handle($client);

        $document->refresh();
        $this->assertSame('failed', $document->processing_status);
        $this->assertSame('Python unavailable', $document->processing_error);
    }

    public function test_invalid_python_response_marks_document_as_failed(): void
    {
        $user = User::factory()->create();
        $session = ChatSession::create([
            'user_id' => $user->id,
            'title' => 'Invalid response test',
        ]);
        $document = Document::create([
            'user_id' => $user->id,
            'chat_session_id' => $session->id,
            'name' => 'sample.pdf',
            'file_path' => 'documents/1/sample.pdf',
            'page_count' => 5,
            'processing_status' => 'pending',
            'metadata' => [],
        ]);

        $client = Mockery::mock(GraphRagClient::class);
        $client->shouldReceive('processDocument')
            ->once()
            ->andReturn(['status' => 'queued']);

        (new DocumentProcessJob($user, $session, [$document->id]))->handle($client);

        $document->refresh();
        $this->assertSame('failed', $document->processing_status);
        $this->assertSame(
            'Python returned an invalid processing job response.',
            $document->processing_error
        );
        $this->assertArrayNotHasKey('job_id', $document->metadata);
    }

}
